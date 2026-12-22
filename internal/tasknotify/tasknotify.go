// Package tasknotify gathers background-task completion notifications for the
// agent loop and the session that drives it.
package tasknotify

import "github.com/Autumn-27/norma/tool"

// Drain returns the manager's pending notifications followed by those from fn.
// Either source may be nil.
func Drain(mgr *tool.Manager, fn func() []tool.Notification) []tool.Notification {
	var notes []tool.Notification
	if mgr != nil {
		notes = mgr.DrainNotifications()
	}
	if fn != nil {
		notes = append(notes, fn()...)
	}
	return notes
}
