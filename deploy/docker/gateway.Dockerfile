# syntax=docker/dockerfile:1
# The Go gateway (default) or the router. Build from the repository root:
#   docker build -f deploy/docker/gateway.Dockerfile -t inference-engine/gateway .
#   docker build -f deploy/docker/gateway.Dockerfile --build-arg CMD=./cmd/router -t inference-engine/router .

FROM golang:1.27-alpine AS build
ARG CMD=.
WORKDIR /src
COPY server/ ./
# Standard library only, so CGO off gives a fully static binary that runs on an empty image.
RUN --mount=type=cache,target=/root/.cache/go-build \
    CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /app ${CMD}

# distroless/static: CA certificates, tzdata, /etc/passwd with a nonroot user. Nothing else.
FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /app /app
USER nonroot:nonroot
EXPOSE 8080
ENTRYPOINT ["/app"]
CMD ["-addr", "0.0.0.0:8080"]
