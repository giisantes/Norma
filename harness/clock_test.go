package harness

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

// preHook is a HookRunner that only looks at calls before they run.
type preHook func(ctx context.Context) (block bool)

func (h preHook) PreToolUse(ctx context.Context, _ string, _ []byte) (bool, string, []byte) {
	return h(ctx), "no", nil
}
func (preHook) PostToolUse(context.Context, string, []byte, []byte, bool) {}
func (preHook) Stop(context.Context, []llm.Message) (bool, []string, string) {
	return false, nil, ""
}

// waitPaused waits d with the run's clock paused, or until the call is given up on.
func waitPaused(ctx context.Context, d time.Duration) (gaveUp bool) {
	resume, ok := PauseClock(ctx)
	if !ok {
		return true
	}
	defer resume()
	select {
	case <-time.After(d):
		return false
	case <-ctx.Done():
		return true
	}
}

// clockRun is a run of the tool "work", which counts its calls, takes `takes` and
// ends early with its context.
func clockRun(calls *atomic.Int32, takes, budget time.Duration, hook preHook, turns ...[]llm.StreamEvent) (QueryInput, *scriptedModel) {
	work := tool.Build(tool.Spec{
		Name:       "work",
		Schema:     map[string]any{"type": "object"},
		Concurrent: func(json.RawMessage) bool { return true },
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(ctx context.Context, _ json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			calls.Add(1)
			select {
			case <-time.After(takes):
			case <-ctx.Done():
			}
			return tool.Text("worked"), nil
		},
	})
	return QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(work),
		PermissionMode: permission.ModeBypass,
		MaxDuration:    budget,
		PausableClock:  true,
		Hooks:          hook,
	}, &scriptedModel{turns: turns}
}

func toolResults(term *Terminal) string {
	var b strings.Builder
	for _, m := range term.Messages {
		for _, c := range m.Content {
			if c.Type == llm.BlockToolResult {
				for _, r := range c.Content {
					b.WriteString(r.Text + "\n")
				}
			}
		}
	}
	return b.String()
}

func TestPausedClockDoesNotUseTheBudget(t *testing.T) {
	for name, block := range map[string]bool{"goes on": false, "blocked": true} {
		t.Run(name, func(t *testing.T) {
			var calls atomic.Int32
			// Two waits in one run, each longer than the budget.
			in, m := clockRun(&calls, 0, 300*time.Millisecond, func(ctx context.Context) bool {
				return waitPaused(ctx, 500*time.Millisecond) || block
			}, toolTurn("a", "work", `{}`), toolTurn("b", "work", `{}`), textTurn("done"))
			term := drain(t, in, QueryDeps{CallModel: m.call})
			if term.Reason != ReasonCompleted {
				t.Fatalf("reason=%v, results:\n%s", term.Reason, toolResults(term))
			}
			if want := map[bool]int32{false: 2, true: 0}[block]; calls.Load() != want {
				t.Errorf("the tool ran %d times, want %d", calls.Load(), want)
			}
		})
	}
}

// After a pause the run has the time it had left, no more.
func TestResumedClockKeepsCounting(t *testing.T) {
	var calls atomic.Int32
	in, m := clockRun(&calls, time.Hour, 400*time.Millisecond, func(ctx context.Context) bool {
		time.Sleep(200 * time.Millisecond) // counts
		return waitPaused(ctx, 500*time.Millisecond)
	}, toolTurn("a", "work", `{}`))
	start := time.Now()
	term := drain(t, in, QueryDeps{CallModel: m.call})
	if term.Reason != ReasonTimeout || calls.Load() != 1 {
		t.Fatalf("reason=%v, calls=%d", term.Reason, calls.Load())
	}
	if d := time.Since(start); d < 850*time.Millisecond || d > 1100*time.Millisecond {
		t.Errorf("the run took %v, want about 900ms", d)
	}
}

// The turn boundary counts as the interrupt does.
func TestPausedTimeDoesNotCountAtTheTurnBoundary(t *testing.T) {
	var calls atomic.Int32
	slow := func(ctx context.Context) bool { return waitPaused(ctx, 300*time.Millisecond) }
	in, m := clockRun(&calls, 0, 200*time.Millisecond, slow, toolTurn("a", "work", `{}`), textTurn("done"))
	if term := drain(t, in, QueryDeps{CallModel: m.call}); term.Reason != ReasonCompleted {
		t.Fatalf("reason=%v", term.Reason)
	}
}

func TestDeadlineEndsAPausedRun(t *testing.T) {
	var calls atomic.Int32
	hookEnded := make(chan bool, 1)
	in, m := clockRun(&calls, 0, time.Hour, func(ctx context.Context) bool {
		hookEnded <- waitPaused(ctx, 20*time.Second)
		return false // the call must not start even so
	}, toolTurn("a", "work", `{}`), textTurn("wrapped up"))
	in.Deadline = time.Now().Add(300 * time.Millisecond)
	in.Settlement = &Settlement{Prompt: "WRAP UP"}
	start := time.Now()
	term := drain(t, in, QueryDeps{CallModel: m.call})
	if term.Reason != ReasonTimeout || term.Text != "wrapped up" || time.Since(start) > 5*time.Second {
		t.Fatalf("reason=%v text=%q after %v", term.Reason, term.Text, time.Since(start))
	}
	if !<-hookEnded {
		t.Error("the hook was not told")
	}
	time.Sleep(50 * time.Millisecond)
	if calls.Load() != 0 {
		t.Error("the tool ran after the run had given up on it")
	}
}

func TestCancelEndsAPausedRun(t *testing.T) {
	var calls atomic.Int32
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	in, m := clockRun(&calls, 0, time.Hour, func(hctx context.Context) bool {
		time.AfterFunc(100*time.Millisecond, cancel)
		waitPaused(hctx, 20*time.Second)
		return false
	}, toolTurn("a", "work", `{}`))
	start := time.Now()
	term := drainWithCtx(t, ctx, in, QueryDeps{CallModel: m.call})
	if term.Reason != ReasonAbortedTools || time.Since(start) > 5*time.Second {
		t.Fatalf("reason=%v after %v", term.Reason, time.Since(start))
	}
	time.Sleep(50 * time.Millisecond)
	if calls.Load() != 0 {
		t.Error("the tool ran after the run was cancelled")
	}
}

// A hook that does not pause and outlasts the budget: the model has been told that the
// call was interrupted, so it must not start afterwards, in the live wrap-up phase.
func TestCallGivenUpOnNeverStarts(t *testing.T) {
	var calls atomic.Int32
	returned := make(chan bool, 1)
	in, m := clockRun(&calls, 0, 100*time.Millisecond, func(ctx context.Context) bool {
		<-ctx.Done()
		_, ok := PauseClock(ctx)
		returned <- ok
		return false
	}, toolTurn("a", "work", `{}`), textTurn("wrapped up"))
	in.Settlement = &Settlement{Prompt: "WRAP UP"}
	term := drain(t, in, QueryDeps{CallModel: m.call})
	if term.Reason != ReasonTimeout {
		t.Fatalf("reason=%v", term.Reason)
	}
	if <-returned {
		t.Error("the clock could be paused after the budget had run out")
	}
	time.Sleep(50 * time.Millisecond)
	if calls.Load() != 0 {
		t.Error("the tool ran after the run had given up on it")
	}
}

// With two calls waiting, the clock runs again only when neither does.
func TestClockIsPausedWhileAnyCallWaits(t *testing.T) {
	var calls, n atomic.Int32
	in, m := clockRun(&calls, 0, 300*time.Millisecond, func(ctx context.Context) bool {
		return waitPaused(ctx, time.Duration(n.Add(1))*400*time.Millisecond)
	}, append(toolTurn("a", "work", `{}`)[:2], toolTurn("b", "work", `{}`)...), textTurn("done"))
	term := drain(t, in, QueryDeps{CallModel: m.call})
	if term.Reason != ReasonCompleted || calls.Load() != 2 {
		t.Fatalf("reason=%v, calls=%d", term.Reason, calls.Load())
	}
}

// Without the option nothing changes: a hook's time counts, and its context outlives
// the budget.
func TestClockIsNotPausableByDefault(t *testing.T) {
	var calls atomic.Int32
	hookCtx := make(chan error, 1)
	in, m := clockRun(&calls, 0, 100*time.Millisecond, func(ctx context.Context) bool {
		resume, _ := PauseClock(ctx)
		defer resume()
		time.Sleep(300 * time.Millisecond)
		hookCtx <- ctx.Err()
		return true
	}, toolTurn("a", "work", `{}`))
	in.PausableClock = false
	in.Deadline = time.Now().Add(-time.Hour) // not used either
	start := time.Now()
	term := drain(t, in, QueryDeps{CallModel: m.call})
	if term.Reason != ReasonTimeout || time.Since(start) > 250*time.Millisecond {
		t.Fatalf("reason=%v after %v", term.Reason, time.Since(start))
	}
	if err := <-hookCtx; err != nil {
		t.Errorf("the hook's context ended: %v", err)
	}
}

// Pausing and resuming around the moment the budget runs out: either the pause holds
// and the context stays alive until resume, or it is refused.
func TestPauseAtTheLimitIsAllOrNothing(t *testing.T) {
	var wg sync.WaitGroup
	for i := range 200 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ctx, clock := newRunClock(context.Background(), 20*time.Millisecond, time.Time{})
			defer clock.close()
			time.Sleep(20*time.Millisecond + time.Duration(i-100)*20*time.Microsecond)
			resume, ok := PauseClock(ctx)
			time.Sleep(5 * time.Millisecond)
			if ok != (ctx.Err() == nil) {
				t.Errorf("paused=%t but the context's error is %v", ok, ctx.Err())
			}
			resume()
			resume() // a second time does nothing
			select {
			case <-ctx.Done():
			case <-time.After(5 * time.Second):
				t.Error("the clock did not run on")
			}
		}()
	}
	wg.Wait()
}

// slowRecorder makes the time run out between a turn's tools and the budget check.
type slowRecorder struct{ d time.Duration }

func (s slowRecorder) RecordMessage(m llm.Message, _ llm.Usage) {
	if len(m.Content) > 0 && m.Content[0].Type == llm.BlockToolResult {
		time.Sleep(s.d)
	}
}
func (slowRecorder) RecordBoundary(llm.BoundaryMeta) {}

// The wrap-up's tools run also when the budget is found to be used up at the turn
// boundary and not while a tool was running.
func TestWrapUpToolsRunAfterTheTurnBoundary(t *testing.T) {
	var calls atomic.Int32
	in, m := clockRun(&calls, 0, 100*time.Millisecond, func(context.Context) bool { return false },
		toolTurn("a", "work", `{}`), toolTurn("b", "work", `{}`), textTurn("wrapped up"))
	in.Settlement = &Settlement{Prompt: "WRAP UP", MaxTurns: 5}
	in.Recorder = slowRecorder{150 * time.Millisecond}
	term := drain(t, in, QueryDeps{CallModel: m.call})
	if term.Reason != ReasonTimeout || term.Text != "wrapped up" || calls.Load() != 2 {
		t.Fatalf("reason=%v text=%q calls=%d", term.Reason, term.Text, calls.Load())
	}
}

// If the system time was set back, the deadline's timer fires before the deadline. It
// must be set again, or nothing ends a paused run.
func TestDeadlineTimerIsSetAgain(t *testing.T) {
	at := time.Unix(0, time.Now().Add(150*time.Millisecond).UnixNano()) // no monotonic reading, as from a Unix time
	ctx, c := newRunClock(context.Background(), time.Hour, at)
	defer c.close()
	resume, ok := PauseClock(ctx)
	if !ok {
		t.Fatal("not paused")
	}
	defer resume()
	c.limit.Stop()
	c.check() // what the timer does when it fires
	select {
	case <-ctx.Done():
		if time.Now().Before(at) {
			t.Error("ended before the deadline")
		}
	case <-time.After(2 * time.Second):
		t.Error("nothing ended the paused run at its deadline")
	}
}
