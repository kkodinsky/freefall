import CoreGraphics
import Foundation
import Testing

@testable import FreefallClient

@Suite struct SkydiveCursorTests {
    @Test func skydiveFlightIsFastLowArcAndLandsOnTarget() {
        let s = CGPoint(x: 100, y: 500), t = CGPoint(x: 900, y: 500)
        let f = Flight.plan(from: s, to: t, at: 0, style: .skydive)
        #expect(f.style == .skydive)
        #expect(f.duration >= 0.16 && f.duration <= 0.36)
        #expect(abs(500 - f.control.y) <= 26)
        let end = f.pose(at: f.duration)
        #expect(abs(end.point.x - t.x) < 0.01 && abs(end.point.y - t.y) < 0.01)
        let mid = f.pose(at: f.duration / 2)
        #expect(abs(mid.tilt) <= Theme.Buddy.maxTilt(for: .skydive))
        #expect(mid.scale <= 1.05)
        #expect(!f.trail(at: f.duration / 2).isEmpty)
        #expect(f.trail(at: f.duration + 0.1).isEmpty)
    }

    @Test func buddyModelSmartIdleAndPostActHold() {
        let m = BuddyModel()
        m.hideWhenIdle = true
        m.followPointer = true
        m.advance(pointer: .zero, now: BuddyModel.now)
        #expect(!m.shouldShowCursor)

        m.isLive = true
        #expect(m.shouldShowCursor)
        m.isLive = false
        #expect(!m.shouldShowCursor)

        let target = CGPoint(x: 600, y: 400)
        m.fly(to: target)
        #expect(m.shouldShowCursor)

        let landedAt = BuddyModel.now + 2.0
        m.advance(pointer: .zero, now: landedAt)
        #expect(m.postActHoldUntil != nil)
        #expect(m.shouldShowCursor)
        #expect(abs(m.pose.tip.x - target.x) < 1 && abs(m.pose.tip.y - target.y) < 1)

        // During the 2.2 s post-act hold, cursor stays parked at the clicked target instead of snapping to pointer.
        m.advance(pointer: CGPoint(x: 50, y: 50), now: landedAt + 0.5)
        #expect(abs(m.pose.tip.x - target.x) < 1 && abs(m.pose.tip.y - target.y) < 1)

        // After postActHoldUntil expires, cursor hides again.
        m.advance(pointer: CGPoint(x: 50, y: 50), now: landedAt + 2.5)
        #expect(m.postActHoldUntil == nil)
        #expect(!m.shouldShowCursor)
    }

    @Test func skydiveBarVisibilityLeavesConfirmAvailable() {
        let m = BuddyModel()
        m.skydiveBarVisible = true
        m.hideWhenIdle = true
        m.requestConfirm(id: "c1", summary: "Send email", countdown: 5)
        #expect(m.confirm != nil)
        #expect(m.shouldShowCursor)
    }

    @Test func hasVisiblePillShowsConfirmWhenHiddenAndErrorOverSkydiveBar() {
        let m = BuddyModel()
        m.skydiveBarVisible = true
        m.visible = false
        m.requestConfirm(id: "c1", summary: "Send email", countdown: 5)
        #expect(m.hasVisiblePill)

        m.answerConfirm(false)
        m.visible = true
        m.set(state: .working, text: "Clicking")
        #expect(!m.hasVisiblePill)

        m.showError("Blocked for safety")
        #expect(m.hasVisiblePill)
    }

    @Test func postActHoldSurvivesIdleTransitionUntilPausedOrExpired() {
        let m = BuddyModel()
        m.hideWhenIdle = true
        m.followPointer = true
        let target = CGPoint(x: 400, y: 300)
        m.fly(to: target)
        let landedAt = BuddyModel.now + 2.0
        m.advance(pointer: .zero, now: landedAt)
        #expect(m.postActHoldUntil != nil)

        m.set(state: .idle, text: "")
        #expect(m.postActHoldUntil != nil)
        #expect(m.shouldShowCursor)

        m.set(state: .paused, text: "Paused")
        #expect(m.postActHoldUntil == nil)
    }

    @Test @MainActor func overlayControllerPreservesCaptureVisibilityAcrossRebuild() {
        let o = OverlayController()
        o.setVisibleToCapture(true)
        o.rebuild()
        #expect(o.visibleToCapture)
        #expect(o.panels.allSatisfy { $0.sharingType == .readOnly })
        o.hide()
    }
}
