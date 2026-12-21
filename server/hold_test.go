package main

import "testing"

// Text goes out at once unless it could be the start of a stop string.
func TestStopFilterHoldsBackOnlyWhatItMust(t *testing.T) {
	f := newStopFilter([]string{"<|eot_id|>"})
	for _, c := range []struct {
		in, out string
		hit     bool
	}{{"Hi", "Hi", false}, {" é", " é", false}, {" a <", " a ", false}, {"b", "<b", false}, {" <|eot", " ", false}, {"_id|>x", "", true}} {
		if out, hit := f.Push(c.in); out != c.out || hit != c.hit {
			t.Errorf("Push(%q) = %q, %v; want %q, %v", c.in, out, hit, c.out, c.hit)
		}
	}
}
