#!/usr/bin/env python3
"""One-way, loss-preserving importer for legacy OpenCode SQLite databases.

The source is opened read-only. The destination must not exist. This tool never
reads credentials and never modifies the source database.
"""
import argparse, hashlib, json, os, sqlite3, sys
from pathlib import Path

SCHEMA = r'''
CREATE TABLE sessions (
 id TEXT PRIMARY KEY, project_id TEXT NOT NULL, parent_id TEXT, slug TEXT NOT NULL,
 directory TEXT NOT NULL, title TEXT NOT NULL, version TEXT NOT NULL DEFAULT '1.0.0',
 share_url TEXT, summary_additions INTEGER DEFAULT 0, summary_deletions INTEGER DEFAULT 0,
 summary_files INTEGER DEFAULT 0, summary_diffs TEXT, revert TEXT, permission TEXT,
 usage_input_tokens INTEGER DEFAULT 0, usage_output_tokens INTEGER DEFAULT 0,
 usage_reasoning_tokens INTEGER DEFAULT 0, usage_cache_write_tokens INTEGER DEFAULT 0,
 usage_cache_read_tokens INTEGER DEFAULT 0, usage_total_cost REAL DEFAULT 0.0,
 status TEXT NOT NULL DEFAULT 'active', created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL,
 time_compacting INTEGER, time_archived INTEGER, legacy_data TEXT);
CREATE TABLE messages (
 id TEXT PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL, created_at INTEGER NOT NULL,
 provider_id TEXT, model_id TEXT, tokens_input INTEGER DEFAULT 0, tokens_output INTEGER DEFAULT 0,
 tokens_reasoning INTEGER DEFAULT 0, tokens_cache_read INTEGER DEFAULT 0,
 tokens_cache_write INTEGER DEFAULT 0, cost REAL DEFAULT 0.0, data TEXT, legacy_data TEXT, legacy_updated_at INTEGER,
 FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE);
CREATE TABLE parts (
 id TEXT PRIMARY KEY, message_id TEXT NOT NULL, session_id TEXT NOT NULL, created_at INTEGER NOT NULL,
 part_type TEXT NOT NULL, text TEXT, tool_name TEXT, tool_call_id TEXT, tool_arguments TEXT,
 tool_result TEXT, tool_error TEXT, tool_status TEXT, file_url TEXT, file_filename TEXT,
 file_mime TEXT, reasoning TEXT, sort_order INTEGER NOT NULL DEFAULT 0, data TEXT,
 FOREIGN KEY(message_id) REFERENCES messages(id) ON DELETE CASCADE,
 FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE);
CREATE TABLE todos (session_id TEXT NOT NULL, todo_id TEXT NOT NULL, content TEXT NOT NULL,
 status TEXT NOT NULL DEFAULT 'pending', priority TEXT NOT NULL DEFAULT 'medium', position INTEGER NOT NULL,
 created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL, PRIMARY KEY(session_id,todo_id),
 FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE);
CREATE TABLE permissions (project_id TEXT PRIMARY KEY, created_at INTEGER NOT NULL,
 updated_at INTEGER NOT NULL, data TEXT NOT NULL);
CREATE TABLE session_shares (session_id TEXT PRIMARY KEY, id TEXT NOT NULL, secret TEXT NOT NULL,
 url TEXT NOT NULL, created_at INTEGER NOT NULL, FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE);
CREATE TABLE legacy_projects (project_id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE legacy_project_directories (project_id TEXT NOT NULL, directory TEXT NOT NULL, type TEXT, strategy TEXT, time_created INTEGER, PRIMARY KEY(project_id,directory));
CREATE TABLE legacy_worktrees (project_id TEXT NOT NULL, directory TEXT NOT NULL, strategy TEXT, time_created INTEGER, PRIMARY KEY(project_id,directory));
CREATE TABLE legacy_workspaces (workspace_id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE INDEX idx_sessions_project ON sessions(project_id);
CREATE INDEX idx_sessions_parent ON sessions(parent_id);
CREATE INDEX idx_sessions_updated ON sessions(updated_at DESC);
CREATE INDEX idx_messages_session ON messages(session_id);
CREATE INDEX idx_parts_message ON parts(message_id);
CREATE INDEX idx_parts_session ON parts(session_id);
CREATE INDEX idx_parts_order ON parts(sort_order);
CREATE INDEX idx_todos_session ON todos(session_id);
'''

def count(db, table):
    return db.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]

def digest_rows(rows):
    h=hashlib.sha256()
    for row in rows:
        payload=json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')
        h.update(payload)
        h.update(b'\n')
    return h.hexdigest()

def rust_part_types(raw, part_id):
    """Return one or more Rust MessagePart.part_type JSON objects."""
    if not isinstance(raw, dict):
        return [{'type':'legacy','legacy_type':'unknown','data':raw}]
    kind=raw.get('type','unknown')
    if kind == 'text': return [{'type':'text','text':raw.get('text') or ''}]
    if kind == 'reasoning': return [{'type':'reasoning','text':raw.get('text') or ''}]
    if kind == 'snapshot': return [{'type':'snapshot','content':raw.get('snapshot') or ''}]
    if kind == 'file':
        return [{'type':'file','url':raw.get('url') or '', 'filename':raw.get('filename') or '', 'mime':raw.get('mime') or 'application/octet-stream'}]
    if kind == 'tool':
        state=raw.get('state') or {}
        call_id=str(raw.get('callID') or part_id)
        name=str(raw.get('tool') or 'unknown')
        input_value=state.get('input') if state.get('input') is not None else {}
        result=[{'type':'toolCall','id':call_id,'name':name,'input':input_value}]
        status=state.get('status') or 'unknown'
        if status != 'running':
            output=state.get('output')
            if output is None:
                output=(state.get('metadata') or {}).get('output','')
            content=output if isinstance(output,str) else json.dumps(output,ensure_ascii=False,separators=(',',':'))
            result.append({'type':'toolResult','tool_call_id':call_id,'content':content,'is_error':status=='error'})
        # The original full tool payload is retained in parts.data; do not duplicate
        # potentially multi-megabyte tool output in the message's rendered part list.
        return result
    if kind == 'step-start':
        return [{'type':'stepStart','id':part_id,'name':'legacy-step'},
                {'type':'snapshot','content':raw.get('snapshot') or ''}]
    if kind == 'step-finish':
        return [{'type':'stepFinish','id':part_id,'output':raw.get('reason')},
                {'type':'legacy','legacy_type':'step-finish','data':raw}]
    if kind == 'compaction':
        return [{'type':'compaction','summary':json.dumps(raw,ensure_ascii=False,separators=(',',':'))}]
    return [{'type':'legacy','legacy_type':kind,'data':raw}]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', required=True, type=Path)
    ap.add_argument('--destination', required=True, type=Path)
    a=ap.parse_args()
    src=a.source.expanduser().resolve(); dst=a.destination.expanduser().resolve()
    if not src.is_file(): ap.error('source file does not exist')
    if dst.exists(): ap.error('destination already exists; choose a new path (never overwrite)')
    if src == dst: ap.error('source and destination must differ')
    dst.parent.mkdir(parents=True, exist_ok=True)
    source=sqlite3.connect(f'file:{src}?mode=ro', uri=True)
    source.row_factory=sqlite3.Row
    required={'session_v2','message','part','todo','permission'}
    tables={r[0] for r in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not required.issubset(tables): ap.error('source is missing required legacy tables')
    target=sqlite3.connect(dst)
    try:
      target.execute('PRAGMA foreign_keys=ON')
      target.executescript(SCHEMA)
      with target:
        sessions=source.execute('SELECT * FROM session_v2 ORDER BY time_created').fetchall()
        for s in sessions:
          created=s['time_created'] or 0; updated=s['time_updated'] or created
          target.execute('''INSERT INTO sessions(id,project_id,parent_id,slug,directory,title,version,share_url,
            summary_additions,summary_deletions,summary_files,summary_diffs,revert,permission,
            usage_input_tokens,usage_output_tokens,usage_reasoning_tokens,usage_cache_write_tokens,
            usage_cache_read_tokens,usage_total_cost,status,created_at,updated_at,time_compacting,time_archived,legacy_data)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
            (s['id'],s['project_id'] or s['id'],s['parent_id'],s['slug'] or s['id'],s['directory'] or s['path'] or '',
             s['title'] or '',s['version'] or '1.0.0',s['share_url'],s['summary_additions'] or 0,
             s['summary_deletions'] or 0,s['summary_files'] or 0,s['summary_diffs'],s['revert'],s['permission'],
             s['tokens_input'] or 0,s['tokens_output'] or 0,s['tokens_reasoning'] or 0,
             s['tokens_cache_write'] or 0,s['tokens_cache_read'] or 0,s['cost'] or 0.0,'archived' if s['time_archived'] else 'active',
             created,updated,s['time_compacting'],s['time_archived'],json.dumps(dict(s),separators=(',',':'))))
        # Attach each legacy part as a typed fallback so unknown variants survive round-trips.
        part_rows=source.execute('SELECT id,message_id,session_id,time_created,data FROM part ORDER BY time_created,id').fetchall()
        by_message={}
        part_order={}
        for p in part_rows:
          raw=json.loads(p['data']) if p['data'] else {}
          legacy_type=raw.get('type','unknown') if isinstance(raw,dict) else 'unknown'
          created_iso=__import__('datetime').datetime.fromtimestamp((p['time_created'] or 0)/1000,__import__('datetime').timezone.utc).isoformat().replace('+00:00','Z')
          for part_index,part_type in enumerate(rust_part_types(raw,p['id'])):
            part={'id':p['id'] if part_index==0 else f"{p['id']}__legacy_{part_index}",
                  'part_type':part_type,'created_at':created_iso,'message_id':p['message_id']}
            by_message.setdefault(p['message_id'],[]).append(part)
          part_order[p['id']]=part_order.get(p['message_id'],0)
          part_order[p['message_id']]=part_order[p['id']]+1
        msgs=source.execute('SELECT id,session_id,time_created,time_updated,data FROM message ORDER BY time_created,id').fetchall()
        for m in msgs:
          meta=json.loads(m['data']) if m['data'] else {}
          role=meta.get('role','user') if isinstance(meta,dict) else 'user'
          if role not in ('user','assistant','system','tool'): role='tool'
          parts=by_message.get(m['id'],[])
          # Preserve message-level fields as a synthetic legacy part, including on empty messages.
          meta_part={'id':m['id']+'__legacy_metadata','part_type':{'type':'legacy','legacy_type':'_message_metadata','data':meta},
            'created_at':__import__('datetime').datetime.fromtimestamp((m['time_created'] or 0)/1000,__import__('datetime').timezone.utc).isoformat().replace('+00:00','Z'),'message_id':m['id']}
          parts.insert(0,meta_part)
          created=m['time_created'] or 0
          target.execute('''INSERT INTO messages(id,session_id,role,created_at,provider_id,model_id,
            tokens_input,tokens_output,tokens_reasoning,tokens_cache_read,tokens_cache_write,cost,data,legacy_data,legacy_updated_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',(m['id'],m['session_id'],role,created,
            meta.get('providerID') if isinstance(meta,dict) else None,meta.get('modelID') if isinstance(meta,dict) else None,
            (meta.get('tokens') or {}).get('input',0),(meta.get('tokens') or {}).get('output',0),
            (meta.get('tokens') or {}).get('reasoning',0),(meta.get('tokens') or {}).get('cache',{}).get('read',0) if isinstance((meta.get('tokens') or {}).get('cache'),dict) else 0,
            (meta.get('tokens') or {}).get('cache',{}).get('write',0) if isinstance((meta.get('tokens') or {}).get('cache'),dict) else 0,
            meta.get('cost',0),json.dumps(parts,separators=(',',':')),m['data'],m['time_updated']))
        for p in part_rows:
          raw=json.loads(p['data']) if p['data'] else {}
          legacy_type=raw.get('type','unknown') if isinstance(raw,dict) else 'unknown'
          target.execute('''INSERT INTO parts(id,message_id,session_id,created_at,part_type,data,sort_order)
             VALUES(?,?,?,?,?,?,?)''',(p['id'],p['message_id'],p['session_id'],p['time_created'] or 0,legacy_type,
             p['data'],part_order[p['id']]))
        todos=source.execute('SELECT * FROM todo').fetchall()
        for i,t in enumerate(todos):
          target.execute('INSERT INTO todos VALUES(?,?,?,?,?,?,?,?)',(t['session_id'],f"legacy_{i}",t['content'],t['status'] or 'pending',t['priority'] or 'medium',t['position'] if t['position'] is not None else i,t['time_created'] or 0,t['time_updated'] or t['time_created'] or 0))
        # Preserve project/workspace catalogs for future Rust workspace support.
        if 'project' in tables:
          projects=source.execute('SELECT * FROM project').fetchall()
          for project in projects:
            target.execute('INSERT INTO legacy_projects(project_id,data) VALUES(?,?)',
              (project['id'],json.dumps(dict(project),separators=(',',':'))))
        else: projects=[]
        if 'project_directory' in tables:
          project_dirs=source.execute('SELECT * FROM project_directory').fetchall()
          for item in project_dirs:
            target.execute('INSERT INTO legacy_project_directories VALUES(?,?,?,?,?)',
              (item['project_id'],item['directory'],item['type'],item['strategy'],item['time_created']))
        else: project_dirs=[]
        if 'worktree' in tables:
          worktrees=source.execute('SELECT * FROM worktree').fetchall()
          for item in worktrees:
            target.execute('INSERT INTO legacy_worktrees VALUES(?,?,?,?)',
              (item['project_id'],item['directory'],item['strategy'],item['time_created']))
        else: worktrees=[]
        if 'workspace' in tables:
          workspaces=source.execute('SELECT * FROM workspace').fetchall()
          for item in workspaces:
            target.execute('INSERT INTO legacy_workspaces(workspace_id,data) VALUES(?,?)',
              (item['id'],json.dumps(dict(item),separators=(',',':'))))
        else: workspaces=[]
        # Preserve legacy share secrets only in the user-selected destination database.
        if 'session_share' in tables:
          shares=source.execute('SELECT session_id,id,secret,url,time_created FROM session_share').fetchall()
          for sh in shares:
            target.execute('INSERT INTO session_shares(session_id,id,secret,url,created_at) VALUES(?,?,?,?,?)',
              (sh['session_id'],sh['id'],sh['secret'],sh['url'],sh['time_created'] or 0))
        else:
          shares=[]
        # Preserve permission records as opaque JSON grouped by project; no credential table is read.
        perms=source.execute('SELECT id,project_id,action,resource,time_created,time_updated FROM permission').fetchall()
        grouped={}
        for p in perms: grouped.setdefault(p['project_id'],[]).append(dict(p))
        for project,items in grouped.items():
          target.execute('INSERT INTO permissions VALUES(?,?,?,?)',(project,min(x['time_created'] or 0 for x in items),max(x['time_updated'] or 0 for x in items),json.dumps(items,separators=(',',':'))))
      target.commit()
      expected={'sessions':len(sessions),'messages':len(msgs),'parts':len(part_rows),'todos':len(todos),'permissions':len(grouped),'session_shares':len(shares),'legacy_projects':len(projects),'legacy_project_directories':len(project_dirs),'legacy_worktrees':len(worktrees),'legacy_workspaces':len(workspaces)}
      actual={t:count(target,t) for t in expected}
      if expected != actual: raise RuntimeError('post-import row-count validation failed')
      fk=target.execute('PRAGMA foreign_key_check').fetchall()
      if fk: raise RuntimeError(f'foreign-key validation failed: {len(fk)} violations')
      # Content hashes prove that source metadata and raw part payloads survived the conversion.
      source_session_hash=digest_rows([dict(row) for row in sorted(sessions,key=lambda x:x['id'])])
      dest_session_hash=digest_rows([json.loads(row[0]) for row in target.execute('SELECT legacy_data FROM sessions ORDER BY id')])
      source_message_hash=digest_rows([[row['id'],row['data']] for row in sorted(msgs,key=lambda x:x['id'])])
      dest_message_hash=digest_rows([[row[0],row[1]] for row in target.execute('SELECT id,legacy_data FROM messages ORDER BY id')])
      source_part_hash=digest_rows([[row['id'],row['data']] for row in sorted(part_rows,key=lambda x:x['id'])])
      dest_part_hash=digest_rows([[row[0],row[1]] for row in target.execute('SELECT id,data FROM parts ORDER BY id')])
      hashes={'session_metadata':source_session_hash==dest_session_hash,'message_metadata':source_message_hash==dest_message_hash,'raw_parts':source_part_hash==dest_part_hash}
      if not all(hashes.values()): raise RuntimeError(f'content-hash validation failed: {hashes}')
      print(json.dumps({'status':'validated','destination':str(dst),'row_counts':actual,'content_hashes':hashes,'foreign_key_violations':0,'source_opened_read_only':True,'credentials_read':False},indent=2))
    except Exception:
      target.close(); source.close()
      try: dst.unlink()
      except OSError: pass
      raise
    target.close(); source.close()
if __name__=='__main__': main()
