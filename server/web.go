package main

import (
	"embed"
	"io/fs"
)

//go:embed web
var webEmbed embed.FS

// webFS is the chat UI (web/index.html, app.js, style.css), compiled into the binary: one file to
// deploy, nothing to install, no build step.
var webFS, _ = fs.Sub(webEmbed, "web")
