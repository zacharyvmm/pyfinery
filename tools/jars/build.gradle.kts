// Writes src/pyfinery/jvm/jars.json: the jars pyfinery.jvm fetches on first use, per feature, each
// with its URL, size and SHA-256, and the platform of the jars of native libraries. Refinery's own
// jars are the assets of a release of the zacharyvmm/refinery fork, whose maven-repository.zip says
// what they need; the rest come from Maven Central.
// Run it when Refinery is upgraded:  gradle -q -p tools/jars manifest  (needs a JDK 25)
// with -PrefineryRelease=maven-<version> to take another release of the fork, or, to try a local build
// of the fork (./gradlew mavenRepository -Pversion=<version> there), with
// -PrefineryRepository=file:///path/to/refinery/build/repo -PrefineryVersion=<version>.
import java.net.URI
import java.security.MessageDigest
import java.util.zip.ZipInputStream

// The java plugin registers how JVM versions and environments are matched when resolving.
plugins { java }

val mavenCentral = "https://repo1.maven.org/maven2"
val localRepository = findProperty("refineryRepository") as String?
val release = (findProperty("refineryRelease") as String?) ?: "maven-0.3.1-fork.20261107.6fbdcb55"
val releaseAssets = "https://github.com/zacharyvmm/refinery/releases/download/$release"
val refinery = (findProperty("refineryVersion") as String?) ?: release.removePrefix("maven-")
val slf4j = "2.0.17"

/** The Maven repository Refinery's jars resolve from: the local one given, or the release's, unpacked once. */
val refineryRepository: URI = localRepository?.let { URI(it) } ?: run {
    val dir = layout.buildDirectory.dir("refinery/$release").get().asFile
    if (!dir.resolve("tools").isDirectory) {
        URI("$releaseAssets/maven-repository.zip").toURL().openStream().use { input ->
            ZipInputStream(input).use { zip ->
                generateSequence { zip.nextEntry }.filterNot { it.isDirectory }.forEach { entry ->
                    val target = dir.resolve(entry.name).normalize()
                    require(target.startsWith(dir)) { "maven-repository.zip has an entry outside it: ${entry.name}" }
                    target.parentFile.mkdirs()
                    target.outputStream().use { zip.copyTo(it) }
                }
            }
        }
    }
    dir.toURI()
}

repositories {
    maven {
        url = refineryRepository
        content { includeGroup("tools.refinery") }
    }
    mavenCentral()
}

fun Configuration.forJar() {
    isCanBeConsumed = false
    // Refinery's build leaves log4j 1 out for its SLF4J bridge.
    exclude(group = "log4j", module = "log4j")
    exclude(group = "ch.qos.reload4j", module = "reload4j")
    // Native Z3 and Ibex solvers, for numeric reasoning in generation: language-semantics depends on
    // them, but neither matching nor scopes call them.
    exclude(group = "tools.refinery.z3")
    exclude(group = "tools.refinery.ibex")
    attributes {
        attribute(Usage.USAGE_ATTRIBUTE, objects.named(Usage.JAVA_RUNTIME))
        attribute(Category.CATEGORY_ATTRIBUTE, objects.named(Category.LIBRARY))
        attribute(LibraryElements.LIBRARY_ELEMENTS_ATTRIBUTE, objects.named(LibraryElements.JAR))
        attribute(Bundling.BUNDLING_ATTRIBUTE, objects.named(Bundling.EXTERNAL))
        attribute(TargetJvmEnvironment.TARGET_JVM_ENVIRONMENT_ATTRIBUTE, objects.named(TargetJvmEnvironment.STANDARD_JVM))
        attribute(TargetJvmVersion.TARGET_JVM_VERSION_ATTRIBUTE, 25)
    }
}

// Parsing, compiling and matching rules. OR-tools comes in through scope reasoning, which matching never runs.
val validation by configurations.creating {
    forJar()
    exclude(group = "com.google.ortools")
}
// Generation: everything, with OR-tools, which solves scopes.
val generation by configurations.creating { forJar() }

dependencies {
    for (feature in listOf("validation", "generation")) {
        // generator-core holds ProblemLoader, the standalone injector and the JSON output of partial
        // models; refinery-generator only adds the Z3 and Ibex semantics on top.
        feature("tools.refinery:refinery-generator-core:$refinery")
        feature("tools.refinery:refinery-store-query-interpreter:$refinery")
        feature("org.slf4j:log4j-over-slf4j:$slf4j")
        feature("org.slf4j:slf4j-nop:$slf4j")
    }
}

fun sha256(file: File): String =
    MessageDigest.getInstance("SHA-256").digest(file.readBytes()).joinToString("") { "%02x".format(it) }

fun quoted(text: String?) = if (text == null) "null" else "\"$text\""

tasks.register("manifest") {
    val features = listOf(validation, generation)
    val target = rootDir.resolve("../../src/pyfinery/jvm/jars.json")
    doLast {
        val out = StringBuilder("{\n  \"refinery\": \"$refinery\",\n  \"java\": 25,\n  \"features\": {\n")
        features.forEachIndexed { i, conf ->
            out.append("    \"${conf.name}\": [\n")
            val artifacts = conf.resolvedConfiguration.resolvedArtifacts.sortedBy { it.file.name }
            artifacts.forEachIndexed { j, a ->
                val id = a.moduleVersion.id
                val classifier = a.classifier?.let { "-$it" } ?: ""
                val path = "${id.group.replace('.', '/')}/${id.name}/${id.version}/" +
                    "${id.name}-${id.version}$classifier.${a.extension}"
                // OR-tools ships its native libraries in one jar per platform: a client fetches only its own.
                val platform = Regex("^ortools-(darwin|linux|win32)-(.+)$").find(id.name)
                    ?.let { "${it.groupValues[1]}-${it.groupValues[2]}" }
                out.append("      {\"file\": \"${a.file.name}\", ")
                val url = when {
                    id.group != "tools.refinery" -> "$mavenCentral/$path"
                    localRepository != null -> "$localRepository/$path"
                    else -> "$releaseAssets/${a.file.name}"  // the assets are the jars, side by side
                }
                out.append("\"url\": \"$url\", ")
                out.append("\"size\": ${a.file.length()}, \"sha256\": \"${sha256(a.file)}\", ")
                out.append("\"platform\": ${quoted(platform)}}")
                out.append(if (j < artifacts.size - 1) ",\n" else "\n")
            }
            out.append(if (i < features.size - 1) "    ],\n" else "    ]\n")
        }
        out.append("  }\n}\n")
        target.writeText(out.toString())
        features.forEach { conf ->
            val files = conf.resolvedConfiguration.resolvedArtifacts.map { it.file }
            println("${conf.name}: ${files.size} jars, ${files.sumOf { it.length() } / 1_000_000} MB (all platforms)")
        }
    }
}
