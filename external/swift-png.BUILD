load("@build_bazel_rules_swift//swift:swift.bzl", "swift_library")

swift_library(
    name = "PNG",
    srcs = glob([
        "Sources/PNG/**/*.swift",
    ]),
    module_name = "PNG",
    visibility = ["//visibility:public"],
    deps = [
        ":LZ77",
    ],
)

swift_library(
    name = "LZ77",
    srcs = glob([
        "Sources/LZ77/**/*.swift",
    ]),
    module_name = "LZ77",
    visibility = ["//visibility:public"],
    deps = [],
)
