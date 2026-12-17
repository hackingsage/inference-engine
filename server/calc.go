package main

// A safe arithmetic evaluator for the chat app's calculator tool: a recursive-descent parser over
// numbers, + - * / % ^, parentheses and a few functions. The input comes from the model, so it is
// untrusted: nothing here can do anything but arithmetic, and runaway sizes are refused.

import (
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
	"unicode"
)

// ANCHOR: calc
// grammar:  expr = term {("+"|"-") term} ; term = power {("*"|"/"|"%") power}
//
//	power = unary ["^" power] ; unary = ["-"|"+"] unary | atom
//	atom = number | "(" expr ")" | func "(" expr {"," expr} ")"
type calc struct {
	s   string
	pos int
}

var calcFuncs = map[string]func([]float64) (float64, error){
	"sqrt": one(math.Sqrt), "abs": one(math.Abs), "round": one(math.Round),
	"floor": one(math.Floor), "ceil": one(math.Ceil), "log": one(math.Log), "ln": one(math.Log),
	"log10": one(math.Log10), "sin": one(math.Sin), "cos": one(math.Cos), "tan": one(math.Tan),
	"min": func(a []float64) (float64, error) { return reduce(a, math.Min) },
	"max": func(a []float64) (float64, error) { return reduce(a, math.Max) },
}

var thousands = regexp.MustCompile(`(\d),(\d{3})\b`)

func Calculate(expr string) (float64, error) {
	if len(expr) > 200 {
		return 0, fmt.Errorf("expression too long")
	}
	// Models write percentages and thousands separators the way people do.
	expr = strings.NewReplacer("×", "*", "÷", "/", "**", "^").Replace(expr)
	for thousands.MatchString(expr) { // "2,480" -> "2480", but leave "max(1, 7)" alone
		expr = thousands.ReplaceAllString(expr, "$1$2")
	}
	c := &calc{s: expr}
	v, err := c.expr(0)
	if err != nil {
		return 0, err
	}
	if c.skip(); c.pos != len(c.s) {
		return 0, fmt.Errorf("unexpected %q at position %d", c.s[c.pos:], c.pos)
	}
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, fmt.Errorf("result is not a finite number")
	}
	return v, nil
}

func (c *calc) expr(depth int) (float64, error) {
	if depth > 50 {
		return 0, fmt.Errorf("expression nested too deeply")
	}
	v, err := c.term(depth)
	for err == nil {
		switch c.peek() {
		case '+', '-':
			op := c.next()
			var r float64
			if r, err = c.term(depth); op == '+' {
				v += r
			} else {
				v -= r
			}
		default:
			return v, nil
		}
	}
	return 0, err
}

func (c *calc) term(depth int) (float64, error) {
	v, err := c.power(depth)
	for err == nil {
		switch c.peek() {
		case '*', '/', '%':
			op := c.next()
			var r float64
			if r, err = c.power(depth); err != nil {
				break
			}
			switch {
			case op == '*':
				v *= r
			case r == 0:
				return 0, fmt.Errorf("division by zero")
			case op == '/':
				v /= r
			default:
				v = math.Mod(v, r)
			}
		default:
			return v, nil
		}
	}
	return 0, err
}

func (c *calc) power(depth int) (float64, error) {
	base, err := c.unary(depth)
	if err != nil || c.peek() != '^' {
		return base, err
	}
	c.next()
	exp, err := c.power(depth + 1) // right-associative: 2^3^2 = 2^9
	if err != nil {
		return 0, err
	}
	if math.Abs(exp) > 1000 {
		return 0, fmt.Errorf("exponent too large")
	}
	return math.Pow(base, exp), nil
}

func (c *calc) unary(depth int) (float64, error) {
	switch c.peek() {
	case '-':
		c.next()
		v, err := c.unary(depth + 1)
		return -v, err
	case '+':
		c.next()
		return c.unary(depth + 1)
	}
	return c.atom(depth)
}

func (c *calc) atom(depth int) (float64, error) {
	c.skip()
	if c.pos >= len(c.s) {
		return 0, fmt.Errorf("unexpected end of expression")
	}
	ch := rune(c.s[c.pos])
	switch {
	case ch == '(':
		c.pos++
		v, err := c.expr(depth + 1)
		if err == nil && c.next() != ')' {
			err = fmt.Errorf("missing )")
		}
		return c.percent(v, err)
	case unicode.IsDigit(ch) || ch == '.':
		start := c.pos
		for c.pos < len(c.s) && (unicode.IsDigit(rune(c.s[c.pos])) || c.s[c.pos] == '.' || c.s[c.pos] == 'e' ||
			(c.s[c.pos] == '-' || c.s[c.pos] == '+') && c.pos > start && c.s[c.pos-1] == 'e') {
			c.pos++
		}
		v, err := strconv.ParseFloat(c.s[start:c.pos], 64)
		return c.percent(v, err)
	case unicode.IsLetter(ch):
		start := c.pos
		for c.pos < len(c.s) && (unicode.IsLetter(rune(c.s[c.pos])) || unicode.IsDigit(rune(c.s[c.pos]))) {
			c.pos++
		}
		name := strings.ToLower(c.s[start:c.pos])
		if name == "pi" {
			return math.Pi, nil
		}
		f, ok := calcFuncs[name]
		if !ok {
			return 0, fmt.Errorf("unknown function %q (allowed: sqrt abs round floor ceil log ln log10 sin cos tan min max, and pi)", name)
		}
		if c.next() != '(' {
			return 0, fmt.Errorf("%s needs parentheses", name)
		}
		var args []float64
		for {
			v, err := c.expr(depth + 1)
			if err != nil {
				return 0, err
			}
			args = append(args, v)
			if sep := c.next(); sep == ')' {
				break
			} else if sep != ',' || len(args) >= 16 {
				return 0, fmt.Errorf("bad argument list for %s", name)
			}
		}
		return f(args)
	}
	return 0, fmt.Errorf("unexpected %q", ch)
}

// percent turns "17.5%" into 0.175 when % is followed by something that isn't an operand.
func (c *calc) percent(v float64, err error) (float64, error) {
	if err == nil && c.peek() == '%' {
		save := c.pos
		c.next()
		if p := c.peek(); p == 0 || p == ')' || p == '+' || p == '-' || p == '*' || p == '/' || p == ',' {
			return v / 100, nil
		}
		c.pos = save // "a % b" is modulo
	}
	return v, err
}

// ANCHOR_END: calc

func (c *calc) skip() {
	for c.pos < len(c.s) && c.s[c.pos] == ' ' {
		c.pos++
	}
}

func (c *calc) peek() byte {
	c.skip()
	if c.pos < len(c.s) {
		return c.s[c.pos]
	}
	return 0
}

func (c *calc) next() byte {
	b := c.peek()
	if b != 0 {
		c.pos++
	}
	return b
}

func one(f func(float64) float64) func([]float64) (float64, error) {
	return func(a []float64) (float64, error) {
		if len(a) != 1 {
			return 0, fmt.Errorf("expects one argument")
		}
		return f(a[0]), nil
	}
}

func reduce(a []float64, f func(float64, float64) float64) (float64, error) {
	v := a[0]
	for _, x := range a[1:] {
		v = f(v, x)
	}
	return v, nil
}

func formatNumber(v float64) string {
	if v == math.Trunc(v) && math.Abs(v) < 1e15 {
		return strconv.FormatFloat(v, 'f', 0, 64)
	}
	return strconv.FormatFloat(v, 'g', 12, 64)
}
