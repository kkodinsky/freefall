import AppKit
import Combine
import FreefallClient
import FreefallCore
import SwiftUI

private final class SkydiveHostingView<V: View>: NSHostingView<V> {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

/// Floating, non-activating top-center control pill modeled after OpenAI Skydive.
/// Lets the user toggle Live voice, inspect live transcripts/task state, switch
/// smoothly between Voice and Type (`Esc` or external click exits typing), cycle modes, and stop running work.
final class SkydiveBarPanel: NSPanel {
    init(contentView: NSView) {
        let size = contentView.frame.size
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: max(size.width, 438), height: max(size.height, 52)),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        self.contentView = contentView
        level = .floating
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        hidesOnDeactivate = false
        isReleasedWhenClosed = false
        isMovableByWindowBackground = true
        becomesKeyOnlyIfNeeded = true
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        sharingType = .none
        setAccessibilityLabel("Freefall Skydive control bar")
    }

    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

final class SkydiveBarModel: ObservableObject {
    @Published var typing = false
}

final class SkydiveBarController {
    private let state: AppState
    private let barModel = SkydiveBarModel()
    private var panel: SkydiveBarPanel?
    private var moveObserver: NSObjectProtocol?
    private var resignKeyObserver: NSObjectProtocol?
    private var screenObserver: NSObjectProtocol?
    private var typingObserver: AnyCancellable?
    private var customOrigin: NSPoint?
    private(set) var isVisible = false
    var onDismiss: (() -> Void)?
    var onVisibilityChanged: ((Bool) -> Void)?
    var onTypingEnded: (() -> Void)?

    init(state: AppState) {
        self.state = state
        typingObserver = barModel.$typing
            .removeDuplicates()
            .dropFirst()
            .sink { [weak self] active in
                guard let self else { return }
                if active {
                    self.panel?.makeKeyAndOrderFront(nil)
                } else {
                    DispatchQueue.main.async { [weak self] in
                        guard let self, !self.barModel.typing else { return }
                        if let p = self.panel {
                            p.makeFirstResponder(nil)
                            if p.isKeyWindow {
                                p.orderOut(nil)
                                if self.isVisible { p.orderFrontRegardless() }
                            }
                        }
                        if self.isVisible { self.onTypingEnded?() }
                    }
                }
            }
    }

    deinit {
        if let moveObserver { NotificationCenter.default.removeObserver(moveObserver) }
        if let resignKeyObserver { NotificationCenter.default.removeObserver(resignKeyObserver) }
        if let screenObserver { NotificationCenter.default.removeObserver(screenObserver) }
    }

    var isTyping: Bool { barModel.typing }

    func setVisible(_ show: Bool, focusTyping: Bool = false) {
        if show {
            ensurePanel()
            guard let panel else { return }
            panel.sharingType = state.letModelSeeFreefall ? .readOnly : .none
            if !isVisible {
                place(panel)
                panel.orderFrontRegardless()
                isVisible = true
                onVisibilityChanged?(true)
            }
            if focusTyping {
                barModel.typing = true
                panel.makeKeyAndOrderFront(nil)
            }
        } else {
            isVisible = false
            panel?.orderOut(nil)
            if barModel.typing { barModel.typing = false }
            onVisibilityChanged?(false)
        }
    }

    func syncCaptureVisibility() {
        panel?.sharingType = state.letModelSeeFreefall ? .readOnly : .none
    }

    private func ensurePanel() {
        guard panel == nil else { return }
        let root = SkydiveBarView(
            state: state,
            bar: barModel,
            onDismiss: { [weak self] in self?.onDismiss?() }
        )
        let host = SkydiveHostingView(rootView: root)
        let fit = host.fittingSize
        host.frame = NSRect(origin: .zero, size: fit.width > 0 ? fit : NSSize(width: 438, height: 52))
        let p = SkydiveBarPanel(contentView: host)
        moveObserver = NotificationCenter.default.addObserver(
            forName: NSWindow.didMoveNotification,
            object: p,
            queue: .main
        ) { [weak self, weak p] _ in
            guard let self, let p, self.isVisible else { return }
            self.customOrigin = p.frame.origin
        }
        resignKeyObserver = NotificationCenter.default.addObserver(
            forName: NSWindow.didResignKeyNotification,
            object: p,
            queue: .main
        ) { [weak self] _ in
            guard let self, self.barModel.typing else { return }
            self.barModel.typing = false
        }
        screenObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.didChangeScreenParametersNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            guard let self, self.isVisible, let p = self.panel else { return }
            self.place(p)
        }
        panel = p
    }

    private func place(_ panel: NSPanel) {
        let screens = NSScreen.screens
        let size = panel.frame.size
        if let customOrigin {
            let customRect = NSRect(origin: customOrigin, size: size)
            if let targetScreen = screens.first(where: { $0.visibleFrame.intersects(customRect) }) {
                let clamped = CommandBox.clamped(customRect, to: targetScreen.visibleFrame)
                panel.setFrameOrigin(clamped.origin)
                return
            }
        }
        let pairs = screens.map { (frame: $0.frame, visible: $0.visibleFrame) }
        guard let visible = CommandBox.visibleFrame(at: NSEvent.mouseLocation, screens: pairs) else { return }
        let origin = CommandBox.floatingOrigin(size: size, visibleFrame: visible, gap: 10)
        panel.setFrameOrigin(origin)
    }
}

private struct SkydiveMicButton: View {
    @ObservedObject var state: AppState

    var body: some View {
        let on = state.live || state.listening
        let level = state.liveMicLevel
        Button {
            if state.listening && !state.live {
                state.stopListening()
            } else {
                state.setLive(!state.live)
            }
        } label: {
            ZStack {
                if on {
                    Circle()
                        .fill(P.skydive.opacity(0.18))
                        .frame(width: 30, height: 30)
                        .scaleEffect(1.0 + level * 0.35)
                }
                Circle()
                    .fill(on ? P.skydive : P.surfaceSunken)
                    .frame(width: 28, height: 28)
                Image(systemName: state.live ? "waveform" : "mic.fill")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(on ? .white : P.skydive)
            }
            .frame(width: 30, height: 30)
        }
        .buttonStyle(.plain)
        .help(state.live ? "Turn Live off" : "Turn Live on")
        .accessibilityLabel(state.live ? "Turn Live off" : "Turn Live on")
    }
}

struct SkydiveBarView: View {
    @ObservedObject var state: AppState
    @ObservedObject var bar: SkydiveBarModel
    var onDismiss: () -> Void = {}

    @FocusState private var fieldFocused: Bool

    private var isWorking: Bool {
        state.current != nil || state.label == .thinking || state.label == .working || state.label == .waiting
    }

    private var isActiveGlow: Bool {
        state.live || state.listening || isWorking
    }

    private var statusTitle: String {
        if state.live {
            let active = (state.liveDetail ?? state.liveProvider).lowercased()
            return active.contains("duplex") ? "Live · Duplex" : "Live"
        }
        if state.listening { return "Listening" }
        switch state.label {
        case .thinking: return "Thinking"
        case .working: return "Working"
        case .waiting: return "Waiting"
        case .error: return "Error"
        case .done: return "Done"
        default: return "Ready"
        }
    }

    private var statusColor: Color {
        switch state.label {
        case .waiting, .paused: return P.hold
        case .error: return P.cutaway
        case .done: return P.landed
        default: return (state.live || state.listening || isWorking) ? P.skydive : P.ink3
        }
    }

    private var bannerLine: String {
        if let active = state.current?.steps.last(where: { $0.status == .active || $0.status == .waiting })?.text,
           !active.isEmpty
        {
            return active
        }
        if let title = state.current?.title, !title.isEmpty {
            return title
        }
        if !state.liveBannerText.isEmpty {
            return state.liveBannerText
        }
        if state.live {
            return state.liveDetail ?? "Listening and watching"
        }
        return "Speak, or click to type"
    }

    private var modeLabel: String {
        switch state.mode {
        case .dryRun: return "Dry"
        case .background: return "Bg"
        case .drive: return "Drive"
        case .guide: return "Guide"
        }
    }

    var body: some View {
        HStack(spacing: 9) {
            SkydiveMicButton(state: state)
            centerContent
            typeToggleButton
            modeChip
            trailingActionButton
        }
        .padding(.horizontal, 8)
        .frame(width: 430, height: 44)
        .floatingSurface(Capsule(), material: .ultraThinMaterial)
        .overlay(
            Capsule().strokeBorder(
                isActiveGlow ? P.skydive.opacity(0.65) : P.hairlineStrong,
                lineWidth: isActiveGlow ? 1.5 : 0.6
            )
        )
        .shadow(color: isActiveGlow ? P.skydiveGlow.opacity(0.32) : .clear, radius: 10, y: 2)
        .padding(4)
        .onKeyPress(.escape) {
            guard bar.typing else { return .ignored }
            bar.typing = false
            return .handled
        }
        .onChange(of: bar.typing) { _, newValue in
            if !newValue { fieldFocused = false }
        }
    }

    @ViewBuilder
    private var centerContent: some View {
        if bar.typing {
            TextField("Tell Freefall what to do…", text: $state.draft)
                .textFieldStyle(.plain)
                .font(T.body)
                .foregroundStyle(P.ink)
                .focused($fieldFocused)
                .onAppear {
                    if bar.typing {
                        DispatchQueue.main.async {
                            if bar.typing { fieldFocused = true }
                        }
                    }
                }
                .onSubmit {
                    state.ask(state.draft)
                    if state.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        bar.typing = false
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
        } else {
            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 5) {
                    Circle().fill(statusColor).frame(width: 6, height: 6)
                    Text(statusTitle)
                        .font(T.caption)
                        .foregroundStyle(P.ink2)
                }
                Text(bannerLine)
                    .font(T.label)
                    .foregroundStyle(P.ink)
                    .lineLimit(1)
                    .truncationMode(!state.liveBannerText.isEmpty && state.current == nil ? .head : .tail)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(Rectangle())
            .onTapGesture {
                bar.typing = true
            }
            .help("Click to type a command")
        }
    }

    private var typeToggleButton: some View {
        Button {
            bar.typing.toggle()
        } label: {
            Image(systemName: bar.typing ? "waveform" : "keyboard")
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(bar.typing ? P.skydive : P.ink2)
                .frame(width: 26, height: 26)
                .background(Circle().fill(bar.typing ? P.skydive.opacity(0.14) : P.surfaceSunken))
        }
        .buttonStyle(.plain)
        .help("Switch between voice and typing")
        .accessibilityLabel("Switch between voice and typing")
    }

    private var modeChip: some View {
        Button {
            state.cycleMode()
        } label: {
            Text(modeLabel)
                .font(T.caption)
                .foregroundStyle(state.mode == .drive ? P.skydive : P.ink2)
                .padding(.horizontal, 8)
                .frame(height: 24)
                .background(Capsule().fill(P.surfaceSunken))
                .overlay(Capsule().stroke(P.hairline, lineWidth: 0.5))
        }
        .buttonStyle(.plain)
        .help("Mode: \(state.mode.title) (click to switch)")
        .accessibilityLabel("Mode \(state.mode.title)")
    }

    private var trailingActionButton: some View {
        Group {
            if isWorking {
                Button {
                    state.stop()
                } label: {
                    ZStack {
                        Circle().fill(P.cutaway.opacity(0.15))
                        RoundedRectangle(cornerRadius: 1.5).fill(P.cutaway).frame(width: 8, height: 8)
                    }
                    .frame(width: 26, height: 26)
                }
                .buttonStyle(.plain)
                .help("Stop task")
                .accessibilityLabel("Stop task")
            } else {
                Button {
                    onDismiss()
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(P.ink3)
                        .frame(width: 24, height: 24)
                        .background(Circle().fill(P.surfaceSunken))
                }
                .buttonStyle(.plain)
                .help("Hide control bar")
                .accessibilityLabel("Hide control bar")
            }
        }
    }
}
