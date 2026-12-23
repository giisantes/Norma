package harness

import (
	"context"
	"sync"
	"time"
)

// runClock counts a run's time against MaxDuration when QueryInput.PausableClock is
// set. It ends the context of the run's tool calls when the budget or the deadline is
// reached.
type runClock struct {
	budgeted bool // there is a MaxDuration
	deadline time.Time
	stop     context.CancelCauseFunc

	mu     sync.Mutex
	left   time.Duration // of the budget, as of since
	since  time.Time     // when the clock last started to run
	paused int           // calls that hold it
	over   bool
	budget *time.Timer
	limit  *time.Timer
}

type runClockKey struct{}

// newRunClock starts a clock. The context it returns ends with ctx, or when the time
// is up, and PauseClock finds the clock in it. A budget of 0 and a zero deadline mean
// none. The context reports no deadline of its own, because a pause would move it.
func newRunClock(ctx context.Context, budget time.Duration, deadline time.Time) (context.Context, *runClock) {
	ctx, stop := context.WithCancelCause(ctx)
	c := &runClock{budgeted: budget > 0, deadline: deadline, stop: stop, left: budget, since: time.Now()}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.budgeted {
		c.budget = time.AfterFunc(budget, c.check)
	}
	if !deadline.IsZero() {
		c.limit = time.AfterFunc(time.Until(deadline), c.check)
	}
	return context.WithValue(ctx, runClockKey{}, c), c
}

// PauseClock stops the clock of the run that the pre-tool hook with this context was
// called for, until resume is called. The clock stands still while any call holds it, so
// the other calls of the turn are not timed either. Resume must be called before the hook
// returns, or the run's MaxDuration never ends it; calling it again does nothing.
//
// It is meant for hooks, but the clock is in the context of the tool calls as well. A tool
// can therefore pause it too, and so can the hooks and tools of a run nested in a tool
// call, unless that run has a clock of its own.
//
// ok is false if the run has already given up on the call. The model is then told that
// the call was interrupted, so the hook should not wait. If the run gives up during the
// pause (it was cancelled, or its Deadline came), ctx ends.
//
// Where the context has no clock, pausing has no effect and ok is true: in a run without
// QueryInput.PausableClock that is not nested in one with it, and in the wrap-up phase
// after the time ran out.
func PauseClock(ctx context.Context) (resume func(), ok bool) {
	if ctx.Err() != nil {
		return func() {}, false
	}
	c, _ := ctx.Value(runClockKey{}).(*runClock)
	if c == nil {
		return func() {}, true
	}
	return c.pause()
}

func (c *runClock) pause() (resume func(), ok bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.upLocked() {
		return func() {}, false
	}
	if c.paused == 0 && c.budgeted {
		c.left -= time.Since(c.since)
		c.budget.Stop()
	}
	c.paused++
	return sync.OnceFunc(c.resume), true
}

func (c *runClock) resume() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.paused--
	if c.paused == 0 && c.budgeted && !c.over {
		c.since = time.Now()
		c.budget = time.AfterFunc(c.left, c.check)
	}
}

// check is what the timers call. A timer that fired just before a pause may call it
// late, so it looks at the time again. The deadline's timer can also fire early, when the
// system time was set back in the meantime; it is then set again.
func (c *runClock) check() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.upLocked() && c.limit != nil {
		c.limit.Reset(time.Until(c.deadline))
	}
}

// up reports whether the run's time is up.
func (c *runClock) up() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.upLocked()
}

func (c *runClock) upLocked() bool {
	if !c.over {
		c.over = c.budgeted && c.paused == 0 && time.Since(c.since) >= c.left ||
			!c.deadline.IsZero() && !time.Now().Before(c.deadline)
		if c.over {
			c.stop(context.DeadlineExceeded)
		}
	}
	return c.over
}

// close releases the clock when the run ends.
func (c *runClock) close() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.over = true
	if c.budget != nil {
		c.budget.Stop()
	}
	if c.limit != nil {
		c.limit.Stop()
	}
	c.stop(nil)
}
