package main

import (
	"math"
	"testing"
)

func TestCalculate(t *testing.T) {
	for expr, want := range map[string]float64{
		"1 + 2 * 3":           7,
		"(1 + 2) * 3":         9,
		"2^3^2":               512,
		"2 ** 10":             1024,
		"-3 + -(-2)":          -1,
		"17.5% * 2480":        434,
		"0.175 * 2,480":       434,
		"1,234,567 / 1":       1234567,
		"(12 + 18 + 27) / 3":  19,
		"sqrt(144) + abs(-1)": 13,
		"max(1, 7, 3) % 4":    3,
		"84 * (1 + 15%)":      96.6,
		"1e3 + 2.5e-1":        1000.25,
		"round(pi * 100)":     314,
	} {
		got, err := Calculate(expr)
		if err != nil || math.Abs(got-want) > 1e-9 {
			t.Errorf("%q = %v, %v; want %v", expr, got, err, want)
		}
	}
}

func TestCalculateRejects(t *testing.T) {
	for _, expr := range []string{
		"", "1 +", "(1 + 2", "1 / 0", "2 ^ 99999", "import os", "__import__('os')", "1; 2", "sqrt(-1)",
		"((((((((((((((((((((((((((((((((((((((((((((((((((((1))))))))))))))))))))))))))))))))))))))))))))))))))",
	} {
		if v, err := Calculate(expr); err == nil {
			t.Errorf("%q: expected an error, got %v", expr, v)
		}
	}
}
