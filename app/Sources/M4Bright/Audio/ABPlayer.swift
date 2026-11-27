// Sample-synchronised A/B playback of an original and an enhanced excerpt.
//
// Both files play continuously on one AVAudioEngine timeline; only their
// volumes change. Switching ramps the two volumes over 25 ms (an equal-gain
// crossfade), so A/B comparisons are instant, click-free and stay in sync.

import AVFoundation
import Observation

@MainActor
@Observable
final class ABPlayer {
    enum Side { case original, enhanced }

    private(set) var isPlaying = false
    private(set) var side: Side = .enhanced
    private(set) var duration: Double = 0
    private(set) var loadedVariant: UUID?
    /// Playback position in seconds (updated ~30 times a second while playing).
    var position: Double = 0

    @ObservationIgnored private let engine = AVAudioEngine()
    @ObservationIgnored private let originalNode = AVAudioPlayerNode()
    @ObservationIgnored private let enhancedNode = AVAudioPlayerNode()
    @ObservationIgnored private var originalFile: AVAudioFile?
    @ObservationIgnored private var enhancedFile: AVAudioFile?
    @ObservationIgnored private var startOffset: Double = 0
    @ObservationIgnored private var ticker: Timer?
    @ObservationIgnored private var rampTimer: Timer?

    init() {
        engine.attach(originalNode)
        engine.attach(enhancedNode)
        engine.connect(originalNode, to: engine.mainMixerNode, format: nil)
        engine.connect(enhancedNode, to: engine.mainMixerNode, format: nil)
    }

    /// Load a variant's before/after files (stops playback).
    func load(variant: Variant) {
        guard let before = variant.beforePath, let after = variant.afterPath else { return }
        stop()
        do {
            let a = try AVAudioFile(forReading: URL(fileURLWithPath: before))
            let b = try AVAudioFile(forReading: URL(fileURLWithPath: after))
            originalFile = a
            enhancedFile = b
            // Reconnect with each file's own format; the mixer converts rates.
            engine.disconnectNodeOutput(originalNode)
            engine.disconnectNodeOutput(enhancedNode)
            engine.connect(originalNode, to: engine.mainMixerNode, format: a.processingFormat)
            engine.connect(enhancedNode, to: engine.mainMixerNode, format: b.processingFormat)
            duration = min(Double(a.length) / a.processingFormat.sampleRate,
                           Double(b.length) / b.processingFormat.sampleRate)
            position = 0
            startOffset = 0
            loadedVariant = variant.id
            applyVolumes(animated: false)
        } catch {
            loadedVariant = nil
        }
    }

    func toggle() {
        isPlaying ? pause() : play()
    }

    func play() {
        guard let a = originalFile, let b = enhancedFile else { return }
        if position >= duration - 0.05 { position = 0 }
        do {
            if !engine.isRunning { try engine.start() }
        } catch { return }
        schedule(a, on: originalNode, from: position)
        schedule(b, on: enhancedNode, from: position)
        startOffset = position
        // Start both nodes on the same future render time: sample-accurate sync.
        let now = engine.outputNode.lastRenderTime ?? AVAudioTime(hostTime: mach_absolute_time())
        let startTime = AVAudioTime(hostTime: now.hostTime + AVAudioTime.hostTime(forSeconds: 0.05))
        originalNode.play(at: startTime)
        enhancedNode.play(at: startTime)
        isPlaying = true
        startTicker()
    }

    func pause() {
        updatePosition()
        originalNode.stop()
        enhancedNode.stop()
        isPlaying = false
        ticker?.invalidate()
    }

    func stop() {
        pause()
        position = 0
    }

    func seek(to seconds: Double) {
        let wasPlaying = isPlaying
        if wasPlaying { pause() }
        position = max(0, min(seconds, duration))
        if wasPlaying { play() }
    }

    func setSide(_ newSide: Side) {
        guard newSide != side else { return }
        side = newSide
        applyVolumes(animated: true)
    }

    func switchSide() { setSide(side == .original ? .enhanced : .original) }

    // MARK: Internals

    private func schedule(_ file: AVAudioFile, on node: AVAudioPlayerNode, from seconds: Double) {
        let rate = file.processingFormat.sampleRate
        let start = AVAudioFramePosition(seconds * rate)
        let frames = AVAudioFrameCount(max(0, file.length - start))
        guard frames > 0 else { return }
        node.scheduleSegment(file, startingFrame: start, frameCount: frames, at: nil)
    }

    private func applyVolumes(animated: Bool) {
        let target: (Float, Float) = side == .original ? (1, 0) : (0, 1)
        rampTimer?.invalidate()
        guard animated, isPlaying else {
            originalNode.volume = target.0
            enhancedNode.volume = target.1
            return
        }
        // 25 ms equal-gain ramp in 5 steps.
        let from = (originalNode.volume, enhancedNode.volume)
        var step = 0
        rampTimer = Timer.scheduledTimer(withTimeInterval: 0.005, repeats: true) { [weak self] timer in
            MainActor.assumeIsolated {
                guard let self else { timer.invalidate(); return }
                step += 1
                let t = Float(step) / 5
                self.originalNode.volume = from.0 + (target.0 - from.0) * t
                self.enhancedNode.volume = from.1 + (target.1 - from.1) * t
                if step >= 5 { timer.invalidate() }
            }
        }
    }

    private func startTicker() {
        ticker?.invalidate()
        ticker = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.updatePosition()
                if self.position >= self.duration - 0.01 {
                    self.pause()
                    self.position = self.duration
                }
            }
        }
    }

    private func updatePosition() {
        guard isPlaying, let nodeTime = enhancedNode.lastRenderTime,
              let playerTime = enhancedNode.playerTime(forNodeTime: nodeTime),
              playerTime.sampleRate > 0 else { return }
        position = startOffset + Double(playerTime.sampleTime) / playerTime.sampleRate
    }
}
