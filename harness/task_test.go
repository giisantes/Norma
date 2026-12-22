package harness

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

// A pending background-task completion is drained into the conversation and the
// loop takes one extra turn so the model can react to it.
func TestTaskNotificationInjected(t *testing.T) {
	mgr, err := tool.NewManager("harness-notify-test")
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	defer mgr.Cleanup()

	task, err := mgr.Spawn(tool.SpawnSpec{Command: "echo hi"})
	if err != nil {
		t.Fatalf("Spawn: %v", err)
	}
	mgr.Background(task.ID)

	// Wait until the task finishes and its notification is queued.
	deadline := time.Now().Add(5 * time.Second)
	for {
		if info, ok := mgr.Get(task.ID); ok && info.Status.Terminal() {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("task did not finish")
		}
		time.Sleep(10 * time.Millisecond)
	}

	// Model: first turn produces no tools (loop should inject the notification and
	// continue); second turn completes.
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		textTurn("first"),
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(tool.NewBash()),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
		Tasks:          mgr,
	}
	term := drain(t, in, QueryDeps{CallModel: m.call})

	if term.Reason != ReasonCompleted || term.Text != "done" {
		t.Fatalf("terminal=%+v", term)
	}
	if m.calls != 2 {
		t.Fatalf("expected the loop to take an extra turn for the notification, calls=%d", m.calls)
	}
	var found bool
	for _, msg := range term.Messages {
		if strings.Contains(msg.Text(), "<task-notification>") && strings.Contains(msg.Text(), task.OutputPath) {
			found = true
		}
	}
	if !found {
		t.Fatal("no task-notification injected into the conversation")
	}
}

// remoteNote is a notification as a host running tools elsewhere would report it.
func remoteNote() tool.Notification {
	return tool.Notification{TaskID: "remote-1", Kind: "bash", Status: tool.TaskCompleted, OutputPath: "/remote/out", Summary: "remote done"}
}

// onceNotes returns a notification source that reports notes on its first call only.
func onceNotes(notes ...tool.Notification) func() []tool.Notification {
	return func() []tool.Notification {
		out := notes
		notes = nil
		return out
	}
}

// messagesContaining returns the text of every message that contains sub.
func messagesContaining(msgs []llm.Message, sub string) []string {
	var out []string
	for _, msg := range msgs {
		if strings.Contains(msg.Text(), sub) {
			out = append(out, msg.Text())
		}
	}
	return out
}

// With no task manager, the function's notification is still injected after tool
// results, once.
func TestTaskNotificationsFuncIsInjectedWithoutAManager(t *testing.T) {
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		toolTurn("c1", "Bash", `{"command":"echo hi"}`),
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:          []llm.Message{llm.UserText("go")},
		Tools:             tool.NewRegistry(tool.NewBash()),
		PermissionMode:    permission.ModeBypass,
		WorkingDir:        t.TempDir(),
		TaskNotifications: onceNotes(remoteNote()),
	}
	term := drain(t, in, QueryDeps{CallModel: m.call})

	if term.Reason != ReasonCompleted || term.Text != "done" || m.calls != 2 {
		t.Fatalf("terminal=%+v calls=%d", term, m.calls)
	}
	// user, assistant(tool_use), user(tool_result), user(notification), assistant(text)
	if len(term.Messages) != 5 {
		t.Fatalf("messages=%d", len(term.Messages))
	}
	if got, want := term.Messages[3].Text(), remoteNote().String(); got != want {
		t.Fatalf("notification message=%q, want %q", got, want)
	}
	if n := len(messagesContaining(term.Messages, "remote-1")); n != 1 {
		t.Fatalf("notification appears %d times, want 1", n)
	}
}

// Both sources are injected together in one message, the manager's first.
func TestTaskNotificationsFuncAndManagerAreCombined(t *testing.T) {
	mgr, err := tool.NewManager("harness-notify-combined-test")
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	defer mgr.Cleanup()

	task, err := mgr.Spawn(tool.SpawnSpec{Command: "echo hi"})
	if err != nil {
		t.Fatalf("Spawn: %v", err)
	}
	mgr.Background(task.ID)

	deadline := time.Now().Add(5 * time.Second)
	for {
		if info, ok := mgr.Get(task.ID); ok && info.Status.Terminal() {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("task did not finish")
		}
		time.Sleep(10 * time.Millisecond)
	}

	m := &scriptedModel{turns: [][]llm.StreamEvent{
		textTurn("first"),
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:          []llm.Message{llm.UserText("go")},
		Tools:             tool.NewRegistry(tool.NewBash()),
		PermissionMode:    permission.ModeBypass,
		WorkingDir:        t.TempDir(),
		Tasks:             mgr,
		TaskNotifications: onceNotes(remoteNote()),
	}
	term := drain(t, in, QueryDeps{CallModel: m.call})

	got := messagesContaining(term.Messages, "<task-notification>")
	if len(got) != 1 {
		t.Fatalf("notification messages=%d, want 1: %q", len(got), got)
	}
	if n := strings.Count(got[0], "<task-notification>"); n != 2 {
		t.Fatalf("blocks=%d, want 2: %q", n, got[0])
	}
	local := strings.Index(got[0], task.OutputPath)
	remote := strings.Index(got[0], "remote-1")
	if local < 0 || remote < 0 || local > remote {
		t.Fatalf("want the manager's block first: %q", got[0])
	}
	if !strings.HasSuffix(got[0], "</task-notification>\n"+remoteNote().String()) {
		t.Fatalf("blocks not joined as expected: %q", got[0])
	}
}

// A notification reported when the model ends its turn makes the loop take
// another turn instead of finishing.
func TestTaskNotificationsFuncAtEndOfTurnTakesAnotherTurn(t *testing.T) {
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		textTurn("first"),
		textTurn("done"),
	}}
	var term *Terminal
	l := &loop{
		ctx: context.Background(),
		in: QueryInput{
			Messages:          []llm.Message{llm.UserText("go")},
			TaskNotifications: onceNotes(remoteNote()),
		},
		deps: QueryDeps{CallModel: m.call},
		yield: func(ev Event, err error) bool {
			if err != nil {
				t.Fatalf("event err: %v", err)
			}
			if ev.Kind == KindResult {
				term = ev.Terminal
			}
			return true
		},
		sem: make(chan struct{}, 1),
	}
	l.deps.withDefaults(l.in)
	l.messages = append([]llm.Message(nil), l.in.Messages...)
	l.run()

	if term == nil || term.Reason != ReasonCompleted || term.Text != "done" || m.calls != 2 {
		t.Fatalf("terminal=%+v calls=%d", term, m.calls)
	}
	if l.lastContinue != ContinueTaskNotification {
		t.Fatalf("lastContinue=%v, want %v", l.lastContinue, ContinueTaskNotification)
	}
	if n := len(messagesContaining(term.Messages, "remote-1")); n != 1 {
		t.Fatalf("notification appears %d times, want 1", n)
	}
}

// With neither source set, a tool turn produces the same history as before.
func TestNilTaskNotificationsFuncChangesNothing(t *testing.T) {
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		toolTurn("c1", "Bash", `{"command":"echo hi"}`),
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:          []llm.Message{llm.UserText("go")},
		Tools:             tool.NewRegistry(tool.NewBash()),
		PermissionMode:    permission.ModeBypass,
		WorkingDir:        t.TempDir(),
		TaskNotifications: nil,
	}
	term := drain(t, in, QueryDeps{CallModel: m.call})
	if term.Reason != ReasonCompleted || term.Text != "done" {
		t.Fatalf("terminal=%+v", term)
	}
	// user, assistant(tool_use), user(tool_result), assistant(text)
	if len(term.Messages) != 4 {
		t.Fatalf("messages=%d", len(term.Messages))
	}
	if m.calls != 2 {
		t.Fatalf("model calls=%d", m.calls)
	}
}
