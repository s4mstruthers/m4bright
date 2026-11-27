// Talks to the Python engine worker (`python -m m4bright serve`).
//
// The worker is started lazily on first use and kept alive, so the AI model
// stays loaded between requests. Messages are JSON lines; every reply carries
// the id of the request it belongs to. Swift task cancellation is forwarded
// to the worker as a `cancel` request, which stops the job between windows.

import Foundation
import OSLog

private let logger = Logger(subsystem: "app.m4bright", category: "engine")

actor EngineClient {
    static let shared = EngineClient()

    private enum Reply {
        case progress(Data)
        case result(Data)
        case failure(EngineError)
    }

    private var process: Process?
    private var input: FileHandle?
    private var nextID = 1
    private var pending: [Int: AsyncStream<Reply>.Continuation] = [:]
    private var readyWaiters: [CheckedContinuation<EngineHello, Error>] = []
    private(set) var hello: EngineHello?

    // MARK: Locating and starting the worker

    /// The Python interpreter to run: the one bundled in the app, an explicit
    /// override for development, or a conda environment named `m4bright`.
    nonisolated static func pythonURL() -> URL? {
        let fm = FileManager.default
        if let bundled = Bundle.main.resourceURL?.appendingPathComponent("engine/bin/python3"),
           fm.isExecutableFile(atPath: bundled.path) {
            return bundled
        }
        if let override = ProcessInfo.processInfo.environment["M4BRIGHT_PYTHON"],
           fm.isExecutableFile(atPath: override) {
            return URL(fileURLWithPath: override)
        }
        let home = fm.homeDirectoryForCurrentUser.path
        let candidates = [
            "/opt/miniconda3/envs/m4bright/bin/python",
            "\(home)/miniconda3/envs/m4bright/bin/python",
            "\(home)/miniforge3/envs/m4bright/bin/python",
            "\(home)/anaconda3/envs/m4bright/bin/python",
            "/opt/homebrew/Caskroom/miniforge/base/envs/m4bright/bin/python",
        ]
        return candidates.first(where: fm.isExecutableFile(atPath:)).map(URL.init(fileURLWithPath:))
    }

    private func logFileHandle() -> FileHandle? {
        let dir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/m4bright", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let file = dir.appendingPathComponent("engine.log")
        if !FileManager.default.fileExists(atPath: file.path) {
            FileManager.default.createFile(atPath: file.path, contents: nil)
        }
        let handle = try? FileHandle(forWritingTo: file)
        _ = try? handle?.seekToEnd()
        return handle
    }

    /// Start the worker (if needed) and wait for its `ready` greeting.
    @discardableResult
    func start() async throws -> EngineHello {
        if let hello, process?.isRunning == true { return hello }
        if process?.isRunning == true {
            return try await withCheckedThrowingContinuation { readyWaiters.append($0) }
        }
        guard let python = Self.pythonURL() else {
            throw EngineError(type: "EngineMissing",
                              message: "The m4bright engine was not found. Reinstall the app, or set M4BRIGHT_PYTHON.")
        }

        let proc = Process()
        proc.executableURL = python
        proc.arguments = ["-m", "m4bright", "serve"]
        var env = ProcessInfo.processInfo.environment
        let engineBin = python.deletingLastPathComponent().path
        // The bundled ffmpeg (or Homebrew's, in development) must come first.
        env["PATH"] = [engineBin, "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"].joined(separator: ":")
        // OpenSSL has the build machine's paths compiled in. Point it at the
        // engine's own config and CA certificates: otherwise it may try to
        // open a file that doesn't exist on this Mac (or, worse, one in a
        // protected folder, which blocks), and HTTPS model downloads would
        // fail certificate verification.
        let engineRoot = python.deletingLastPathComponent().deletingLastPathComponent()
        let ssl = engineRoot.appendingPathComponent("ssl")
        if FileManager.default.fileExists(atPath: ssl.appendingPathComponent("cacert.pem").path) {
            env["OPENSSL_CONF"] = ssl.appendingPathComponent("openssl.cnf").path
            env["SSL_CERT_FILE"] = ssl.appendingPathComponent("cacert.pem").path
            env["SSL_CERT_DIR"] = ssl.appendingPathComponent("certs").path
        }
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["TQDM_DISABLE"] = "1"
        proc.environment = env

        let stdinPipe = Pipe(), stdoutPipe = Pipe()
        proc.standardInput = stdinPipe
        proc.standardOutput = stdoutPipe
        proc.standardError = logFileHandle() ?? FileHandle.nullDevice
        proc.terminationHandler = { [weak self] p in
            Task { await self?.workerExited(status: p.terminationStatus) }
        }
        try proc.run()
        logger.info("Engine started: \(python.path, privacy: .public)")
        process = proc
        input = stdinPipe.fileHandleForWriting
        hello = nil

        // If the worker never says hello, fail instead of waiting forever.
        Task { [weak self] in
            try? await Task.sleep(for: .seconds(90))
            await self?.startupTimedOut(proc)
        }

        // Read replies line by line on a background task.
        let reader = stdoutPipe.fileHandleForReading
        Task.detached { [weak self] in
            do {
                for try await line in reader.bytes.lines {
                    await self?.handle(line: line)
                }
            } catch {
                logger.error("Engine read failed: \(error.localizedDescription, privacy: .public)")
            }
        }
        return try await withCheckedThrowingContinuation { readyWaiters.append($0) }
    }

    private func startupTimedOut(_ proc: Process) {
        guard hello == nil, process === proc else { return }
        proc.terminate()
        let error = EngineError(type: "EngineTimeout",
                                message: "The enhancement engine did not start within 90 seconds. See ~/Library/Logs/m4bright/engine.log.")
        for w in readyWaiters { w.resume(throwing: error) }
        readyWaiters.removeAll()
    }

    private func workerExited(status: Int32) {
        logger.warning("Engine exited with status \(status)")
        process = nil
        input = nil
        hello = nil
        let error = EngineError(type: "EngineStopped", message: "The enhancement engine stopped unexpectedly (status \(status)). It will restart on the next request.")
        for c in pending.values { c.yield(.failure(error)); c.finish() }
        pending.removeAll()
        for w in readyWaiters { w.resume(throwing: error) }
        readyWaiters.removeAll()
    }

    // MARK: Message handling

    private func handle(line: String) {
        guard let data = line.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let id = obj["id"] as? Int else {
            logger.error("Unparseable engine line: \(line, privacy: .public)")
            return
        }
        if id == 0, obj["event"] as? String == "ready" {
            if let payload = obj["data"], let json = try? JSONSerialization.data(withJSONObject: payload),
               let decoded = try? Self.decoder.decode(EngineHello.self, from: json) {
                hello = decoded
                for w in readyWaiters { w.resume(returning: decoded) }
                readyWaiters.removeAll()
            }
            return
        }
        guard let continuation = pending[id] else { return }
        if obj["event"] != nil, let payload = obj["data"],
           let json = try? JSONSerialization.data(withJSONObject: payload) {
            continuation.yield(.progress(json))
        } else if let result = obj["result"] {
            let json = (try? JSONSerialization.data(withJSONObject: result, options: [.fragmentsAllowed])) ?? Data("{}".utf8)
            continuation.yield(.result(json))
            continuation.finish()
            pending[id] = nil
        } else if let err = obj["error"] as? [String: Any] {
            continuation.yield(.failure(EngineError(type: err["type"] as? String ?? "Error",
                                                    message: err["message"] as? String ?? "Unknown error")))
            continuation.finish()
            pending[id] = nil
        }
    }

    private func send(_ object: [String: Any]) throws {
        guard let input else { throw EngineError(type: "EngineStopped", message: "The engine is not running.") }
        var data = try JSONSerialization.data(withJSONObject: object)
        data.append(0x0A)
        try input.write(contentsOf: data)
    }

    private func open(_ method: String, _ params: [String: Any]) throws -> (Int, AsyncStream<Reply>) {
        let id = nextID
        nextID += 1
        let (stream, continuation) = AsyncStream<Reply>.makeStream()
        pending[id] = continuation
        try send(["id": id, "method": method, "params": params])
        return (id, stream)
    }

    private func cancelRequest(_ id: Int) {
        try? send(["id": nextID, "method": "cancel", "params": ["target": id]])
        nextID += 1
    }

    static let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return d
    }()

    // MARK: Public API

    /// Call an engine method, receiving progress events, and decode its result.
    func call<T: Decodable & Sendable>(
        _ method: String,
        _ params: [String: Any] = [:],
        as type: T.Type,
        progress: (@Sendable (ProgressEvent) -> Void)? = nil
    ) async throws -> T {
        try await start()
        let (id, stream) = try open(method, params)
        return try await withTaskCancellationHandler {
            for await reply in stream {
                switch reply {
                case .progress(let data):
                    if let progress, let event = try? Self.decoder.decode(ProgressEvent.self, from: data) {
                        progress(event)
                    }
                case .result(let data):
                    return try Self.decoder.decode(T.self, from: data)
                case .failure(let error):
                    throw error
                }
            }
            throw EngineError(type: "EngineStopped", message: "The engine closed the connection.")
        } onCancel: {
            Task { await self.cancelRequest(id) }
        }
    }

    /// Stop the worker (called when the app quits).
    func stop() {
        try? input?.close()
        process?.terminate()
    }
}
