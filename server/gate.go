package main

import (
	"context"
	"errors"
	"sync/atomic"
)

var errQueueFull = errors.New("server busy: request queue is full")

// ANCHOR: gate
// Gate admits `slots` requests at once and lets at most `maxQueue` wait. Bounding the queue is
// "load shedding": past some depth, waiting only grows latency for everyone, so we fail fast with 429.
type Gate struct {
	slots    chan struct{} // buffered channel used as a counting semaphore
	waiting  atomic.Int64
	maxQueue int64
}

func NewGate(slots, maxQueue int) *Gate {
	return &Gate{slots: make(chan struct{}, slots), maxQueue: int64(maxQueue)}
}

// Acquire blocks until a slot is free, the queue is full, or ctx is cancelled.
// On success the caller must call the returned release func exactly once.
func (g *Gate) Acquire(ctx context.Context) (func(), error) {
	_, span := startSpan(ctx, "gateway.queue_wait") // tracing: how long this request waited for a slot
	defer span.EndSpan()
	if g.waiting.Add(1) > g.maxQueue {
		g.waiting.Add(-1)
		span.Fail(errQueueFull)
		return nil, errQueueFull
	}
	defer g.waiting.Add(-1)
	select {
	case g.slots <- struct{}{}:
		return func() { <-g.slots }, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// ANCHOR_END: gate

func (g *Gate) Waiting() int64 { return g.waiting.Load() }
