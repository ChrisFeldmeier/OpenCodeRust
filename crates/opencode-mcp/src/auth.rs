//! Persistent storage for MCP OAuth credentials.
//!
//! Mirrors the TypeScript `McpAuth` namespace – stores tokens, client info,
//! code verifiers and OAuth state in a JSON file inside the user data directory.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use tokio::fs;

/// OAuth tokens obtained from the authorization server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OAuthTokens {
    #[serde(rename = "accessToken", alias = "access_token")]
    pub access_token: String,
    #[serde(
        rename = "refreshToken",
        alias = "refresh_token",
        skip_serializing_if = "Option::is_none"
    )]
    pub refresh_token: Option<String>,
    /// Unix timestamp (seconds) at which the access token expires.
    #[serde(
        rename = "expiresAt",
        alias = "expires_at",
        skip_serializing_if = "Option::is_none"
    )]
    pub expires_at: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
}

/// Dynamically-registered (or pre-configured) client information.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OAuthClientInfo {
    #[serde(rename = "clientId", alias = "client_id")]
    pub client_id: String,
    #[serde(
        rename = "clientSecret",
        alias = "client_secret",
        skip_serializing_if = "Option::is_none"
    )]
    pub client_secret: Option<String>,
    #[serde(
        rename = "clientIdIssuedAt",
        alias = "client_id_issued_at",
        skip_serializing_if = "Option::is_none"
    )]
    pub client_id_issued_at: Option<f64>,
    #[serde(
        rename = "clientSecretExpiresAt",
        alias = "client_secret_expires_at",
        skip_serializing_if = "Option::is_none"
    )]
    pub client_secret_expires_at: Option<f64>,
}

/// A single entry in the auth store, keyed by MCP server name.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AuthEntry {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens: Option<OAuthTokens>,
    #[serde(
        rename = "clientInfo",
        alias = "client_info",
        skip_serializing_if = "Option::is_none"
    )]
    pub client_info: Option<OAuthClientInfo>,
    #[serde(
        rename = "codeVerifier",
        alias = "code_verifier",
        skip_serializing_if = "Option::is_none"
    )]
    pub code_verifier: Option<String>,
    #[serde(
        rename = "oauthState",
        alias = "oauth_state",
        skip_serializing_if = "Option::is_none"
    )]
    pub oauth_state: Option<String>,
    /// The server URL these credentials belong to – invalidated on URL change.
    #[serde(
        rename = "serverUrl",
        alias = "server_url",
        skip_serializing_if = "Option::is_none"
    )]
    pub server_url: Option<String>,
}
/// Resolve the path to the auth JSON file.
fn auth_file_path() -> PathBuf {
    let data_dir = dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("opencode");
    data_dir.join("mcp-auth.json")
}

/// Read the entire auth store from disk.
async fn read_all() -> HashMap<String, AuthEntry> {
    let path = auth_file_path();
    match fs::read_to_string(&path).await {
        Ok(contents) => serde_json::from_str(&contents).unwrap_or_default(),
        Err(_) => HashMap::new(),
    }
}

/// Write the entire auth store to disk (creates parent dirs as needed).
async fn write_all(data: &HashMap<String, AuthEntry>) -> Result<(), std::io::Error> {
    let path = auth_file_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).await?;
    }
    let json = serde_json::to_string_pretty(data)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    let temp_path = path.with_extension("json.tmp");
    fs::write(&temp_path, json).await?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&temp_path, std::fs::Permissions::from_mode(0o600)).await?;
    }
    fs::rename(&temp_path, &path).await
}

// ---------------------------------------------------------------------------
// Public API – mirrors TS McpAuth namespace
// ---------------------------------------------------------------------------

/// Get the auth entry for a given MCP server name.
pub async fn get(mcp_name: &str) -> Option<AuthEntry> {
    let data = read_all().await;
    data.get(mcp_name).cloned()
}

/// Get the auth entry only if it was stored for the same `server_url`.
pub async fn get_for_url(mcp_name: &str, server_url: &str) -> Option<AuthEntry> {
    let entry = get(mcp_name).await?;
    match &entry.server_url {
        Some(url) if url == server_url => Some(entry),
        _ => None,
    }
}
/// Persist an auth entry (optionally updating the server URL).
pub async fn set(
    mcp_name: &str,
    entry: AuthEntry,
    server_url: Option<&str>,
) -> Result<(), std::io::Error> {
    let mut data = read_all().await;
    let mut entry = entry;
    if let Some(url) = server_url {
        entry.server_url = Some(url.to_string());
    }
    data.insert(mcp_name.to_string(), entry);
    write_all(&data).await
}

/// Remove all stored auth data for a server.
pub async fn remove(mcp_name: &str) -> Result<(), std::io::Error> {
    let mut data = read_all().await;
    data.remove(mcp_name);
    write_all(&data).await
}

/// Update only the tokens portion of an entry.
pub async fn update_tokens(
    mcp_name: &str,
    tokens: OAuthTokens,
    server_url: Option<&str>,
) -> Result<(), std::io::Error> {
    let mut entry = get(mcp_name).await.unwrap_or_default();
    entry.tokens = Some(tokens);
    set(mcp_name, entry, server_url).await
}

/// Update only the client info portion of an entry.
pub async fn update_client_info(
    mcp_name: &str,
    info: OAuthClientInfo,
    server_url: Option<&str>,
) -> Result<(), std::io::Error> {
    let mut entry = get(mcp_name).await.unwrap_or_default();
    entry.client_info = Some(info);
    set(mcp_name, entry, server_url).await
}

/// Store the PKCE code verifier.
pub async fn update_code_verifier(
    mcp_name: &str,
    code_verifier: &str,
) -> Result<(), std::io::Error> {
    let mut entry = get(mcp_name).await.unwrap_or_default();
    entry.code_verifier = Some(code_verifier.to_string());
    set(mcp_name, entry, None).await
}

/// Clear the stored code verifier.
pub async fn clear_code_verifier(mcp_name: &str) -> Result<(), std::io::Error> {
    if let Some(mut entry) = get(mcp_name).await {
        entry.code_verifier = None;
        set(mcp_name, entry, None).await?;
    }
    Ok(())
}
/// Store the OAuth state parameter.
pub async fn update_oauth_state(mcp_name: &str, state: &str) -> Result<(), std::io::Error> {
    let mut entry = get(mcp_name).await.unwrap_or_default();
    entry.oauth_state = Some(state.to_string());
    set(mcp_name, entry, None).await
}

/// Read the stored OAuth state.
pub async fn get_oauth_state(mcp_name: &str) -> Option<String> {
    get(mcp_name).await.and_then(|e| e.oauth_state)
}

/// Clear the stored OAuth state.
pub async fn clear_oauth_state(mcp_name: &str) -> Result<(), std::io::Error> {
    if let Some(mut entry) = get(mcp_name).await {
        entry.oauth_state = None;
        set(mcp_name, entry, None).await?;
    }
    Ok(())
}

/// Check whether stored tokens are expired.
/// Returns `None` if no tokens exist, `Some(false)` if not expired (or no
/// expiry set), `Some(true)` if expired.
pub fn is_token_expired(entry: &AuthEntry) -> Option<bool> {
    let tokens = entry.tokens.as_ref()?;
    match tokens.expires_at {
        Some(exp) => {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs_f64();
            Some(exp < now)
        }
        None => Some(false),
    }
}

#[cfg(test)]
mod compatibility_tests {
    use super::AuthEntry;
    use std::collections::HashMap;

    #[test]
    fn reads_typescript_camel_case_mcp_auth_store() {
        let json = r#"{"supabase":{"serverUrl":"https://example.invalid/mcp","clientInfo":{"clientId":"fixture-client","clientSecret":"fixture-secret","clientSecretExpiresAt":0},"tokens":{"accessToken":"fixture-access","refreshToken":"fixture-refresh","expiresAt":2000000000,"scope":"read"}}}"#;
        let parsed: HashMap<String, AuthEntry> =
            serde_json::from_str(json).expect("camelCase auth store parses");
        let entry = parsed.get("supabase").expect("MCP entry exists");
        assert_eq!(
            entry.server_url.as_deref(),
            Some("https://example.invalid/mcp")
        );
        assert_eq!(
            entry.client_info.as_ref().map(|v| v.client_id.as_str()),
            Some("fixture-client")
        );
        assert_eq!(
            entry.tokens.as_ref().map(|v| v.access_token.as_str()),
            Some("fixture-access")
        );
        let serialized = serde_json::to_value(&parsed).expect("auth store serializes");
        assert!(serialized["supabase"]["tokens"]["accessToken"].is_string());
        assert!(serialized["supabase"]["clientInfo"]["clientId"].is_string());
        assert_eq!(
            serialized["supabase"]["serverUrl"],
            "https://example.invalid/mcp"
        );
    }

    #[test]
    fn parses_real_auth_file_when_fixture_path_is_supplied() {
        let Ok(path) = std::env::var("OPENCODE_MCP_AUTH_FIXTURE") else {
            return;
        };
        let content = std::fs::read_to_string(path).expect("read supplied auth fixture");
        let parsed: HashMap<String, AuthEntry> =
            serde_json::from_str(&content).expect("real MCP auth file parses");
        let supabase = parsed.get("supabase").expect("Supabase entry exists");
        assert!(
            supabase
                .server_url
                .as_deref()
                .is_some_and(|url| !url.is_empty())
        );
        assert!(
            supabase
                .tokens
                .as_ref()
                .is_some_and(|tokens| !tokens.access_token.is_empty())
        );
    }

    #[test]
    fn reads_legacy_snake_case_auth_entries_too() {
        let json = r#"{"example":{"server_url":"https://example.invalid","tokens":{"access_token":"fixture"}}}"#;
        let parsed: HashMap<String, AuthEntry> =
            serde_json::from_str(json).expect("snake_case auth store parses");
        assert_eq!(
            parsed["example"].tokens.as_ref().unwrap().access_token,
            "fixture"
        );
    }
}
