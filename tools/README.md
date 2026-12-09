# Legacy OpenCode database importer

`import_legacy_db.py` copies a legacy OpenCode SQLite database into a **new**
SQLite database using the Rust application's storage schema. It is intended
for migration experiments and compatibility testing, not as an automatic
in-place upgrade.

## Usage

```sh
python3 tools/import_legacy_db.py \
  --source /path/to/legacy/opencode.db \
  --destination /path/to/new/opencode-rust.db
```

The destination must not already exist. The importer opens the source with
SQLite read-only mode and never writes to it. It does not read the legacy
`credential` table. Choose a destination on a filesystem with enough free space;
large conversation databases can require substantial temporary and destination
storage.

On success, the command prints row counts and validation results. It checks
foreign-key integrity and compares hashes of the original session metadata,
message envelopes, and raw part payloads with the imported copies. A non-zero
exit or validation error means the destination should not be used.

## Scope and limitations

- Conversation sessions, messages, parts, todos, permission records, session
  shares, and available project/worktree/workspace catalog records are copied.
- Known legacy message-part types are converted to Rust message-part types.
  Unknown types and original raw part payloads are retained for loss recovery.
- Legacy todo IDs are synthesized because the legacy schema does not provide
  stable todo IDs. Permission and project catalogs are retained for later
  integration where the Rust application does not yet have equivalent models.
- Credential records are deliberately excluded. Provider and MCP authentication
  must be configured separately in the Rust application's supported auth store.
- This tool does not migrate plugin state, validate live provider access, or
  guarantee that every imported legacy feature has equivalent UI behavior.

Always make and verify a separate backup before migration work. Test the output
with the exact Rust application version you intend to run. Do not point the Rust
application at your only copy of an existing database.
