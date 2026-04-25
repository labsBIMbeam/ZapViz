# ZapViz LNbits Extension

This folder contains a minimal LNbits extension prototype for ZapViz.

Copy `lnbits_extension/zapviz` into the LNbits extensions directory as `zapviz`, then restart or
reload LNbits. The extension is intentionally small so dni can adapt it to his node setup.

See `zapviz/README.md` for the extension contract and local test flow.

## Hand-off

For a manual test on dni's node, send the `zapviz` folder or the generated ZIP:

```text
dist/zapviz-lnbits-extension.zip
dist/zapviz-lnbits-extension.sha256
```

For an installable LNbits manifest, upload the ZIP to a GitHub release, then fill
`zapviz/manifest.json` with the release `archive` URL and matching SHA256 hash.
