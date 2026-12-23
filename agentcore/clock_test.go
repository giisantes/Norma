package agentcore

import (
	"context"
	"iter"
	"testing"
	"time"

	"github.com/Autumn-27/norma/harness"
	"github.com/Autumn-27/norma/hook"
	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

// The session passes both clock options on: a wait longer than the budget is survived,
// and the deadline ends one.
func TestSessionPausesItsClock(t *testing.T) {
	for _, tc := range []struct {
		name     string
		deadline time.Duration
		want     harness.TerminalReason
	}{{"no deadline", 0, harness.ReasonCompleted}, {"deadline", 250 * time.Millisecond, harness.ReasonTimeout}} {
		t.Run(tc.name, func(t *testing.T) {
			turns := [][]llm.StreamEvent{{
				{Type: llm.SEToolUseStart, ToolID: "a", ToolName: "Bash"},
				{Type: llm.SEToolInputJSON, Text: `{"command":"true"}`},
				{Type: llm.SEMessageDelta, StopReason: "tool_use"},
				{Type: llm.SEMessageStop},
			}, textTurn("done")}
			opts := Options{
				Tools: tool.DefaultTools(), PermissionMode: permission.ModeBypass, WorkingDir: t.TempDir(),
				MaxDuration: 150 * time.Millisecond, PausableClock: true,
				Hooks: hook.NewRegistry().On(hook.PreToolUse, func(ctx context.Context, _ hook.Event) hook.Result {
					resume, _ := harness.PauseClock(ctx)
					defer resume()
					select {
					case <-time.After(400 * time.Millisecond):
					case <-ctx.Done():
					}
					return hook.Result{Decision: "block"}
				}),
				Deps: harness.QueryDeps{CallModel: func(context.Context, llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
					evs := turns[0]
					turns = turns[1:]
					return func(yield func(llm.StreamEvent, error) bool) {
						for _, e := range evs {
							if !yield(e, nil) {
								return
							}
						}
					}
				}},
			}
			if tc.deadline > 0 {
				opts.Deadline = time.Now().Add(tc.deadline)
			}
			s := NewSession(opts)
			defer s.Close()
			for ev := range mustEvents(t, s, "go") {
				if ev.Kind == harness.KindResult && ev.Terminal.Reason != tc.want {
					t.Errorf("reason=%v, want %v", ev.Terminal.Reason, tc.want)
				}
			}
		})
	}
}
