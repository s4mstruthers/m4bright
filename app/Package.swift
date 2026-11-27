// swift-tools-version: 6.0
//
// m4bright for macOS: the SwiftUI app. Built with SwiftPM so it builds the
// same way locally and in CI; `scripts/build-app.sh` wraps the executable
// into a signed m4bright.app with the bundled Python engine.
import PackageDescription

let package = Package(
    name: "M4Bright",
    platforms: [.macOS(.v15)],
    targets: [
        .executableTarget(
            name: "M4Bright",
            path: "Sources/M4Bright",
            swiftSettings: [
                // Swift 5 language mode: AVFoundation and Process callbacks
                // are not yet fully Sendable-annotated.
                .swiftLanguageMode(.v5),
            ]
        ),
        .testTarget(
            name: "M4BrightTests",
            dependencies: ["M4Bright"],
            path: "Tests/M4BrightTests",
            resources: [.copy("Fixtures")],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
