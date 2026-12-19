//! Explicit local search, queue controls and conversation lifecycle.
use super::*;

#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct ImportJob {
    pub id: String,
    pub path: String,
    pub status: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub stage: Option<String>,
    #[serde(default)]
    pub stage_progress: Option<u8>,
    #[serde(default)]
    pub processed_files: usize,
    #[serde(default)]
    pub total_files: usize,
    #[serde(default)]
    pub skipped_files: usize,
    #[serde(default)]
    pub current_file: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
}

impl ImportJob {
    pub fn active(&self) -> bool {
        matches!(self.status.as_str(), "running" | "queued" | "cancelling")
    }

    pub fn retryable(&self) -> bool {
        matches!(self.status.as_str(), "failed" | "cancelled")
    }
}

#[derive(Deserialize)]
struct ImportQueue {
    jobs: Vec<ImportJob>,
}

#[derive(Deserialize)]
pub(crate) struct JobFiles {
    pub job_id: String,
    pub offset: usize,
    pub total: usize,
    pub files: Vec<JobFile>,
}
#[derive(Deserialize)]
pub(crate) struct JobFile {
    pub path: String,
    pub status: String,
    pub error: Option<String>,
    pub doc_id: Option<String>,
}

#[derive(Deserialize)]
struct SearchResults {
    sources: Vec<SourceChunk>,
}

impl ApiClient {
    pub fn job_files(&self, id: &str, offset: usize, failed: bool) -> Result<JobFiles, ApiError> {
        let status = if failed { "&status=failed" } else { "" };
        self.request_json(
            Method::GET,
            &format!(
                "/jobs/{}/files?limit=15&offset={offset}{status}",
                path_segment(id)
            ),
            None,
        )
    }
    pub fn storage_counts(&self) -> Result<Value, ApiError> {
        self.request_value(Method::GET, "/privacy/storage", None)
    }

    pub fn jobs(&self) -> Result<Vec<ImportJob>, ApiError> {
        self.request_json::<ImportQueue>(Method::GET, "/jobs", None)
            .map(|result| result.jobs)
    }

    pub fn change_job(&self, job_id: &str, retry: bool) -> Result<ImportJob, ApiError> {
        let action = if retry { "retry" } else { "cancel" };
        self.request_json(
            Method::POST,
            &format!("/jobs/{}/{action}", path_segment(job_id)),
            None,
        )
    }

    pub fn keyword_search(&self, text: &str) -> Result<Vec<SourceChunk>, ApiError> {
        self.request_json::<SearchResults>(
            Method::GET,
            &format!("/documents/search?q={}&limit=20", path_segment(text)),
            None,
        )
        .map(|result| result.sources)
    }

    pub fn set_archived(&self, id: &str, archive: bool) -> Result<Value, ApiError> {
        let action = if archive { "archive" } else { "restore" };
        self.request_value(
            Method::POST,
            &format!("/conversations/{}/{action}", path_segment(id)),
            None,
        )
    }

    pub fn archived_conversations(&self) -> Result<Vec<Conversation>, ApiError> {
        self.request_json::<ConversationsResponse>(
            Method::GET,
            "/conversations?archived=true",
            None,
        )
        .map(|response| response.conversations)
    }

    pub fn feedback(&self, body: Value) -> Result<Value, ApiError> {
        self.request_value(Method::POST, "/feedback", Some(body))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn jobs_keep_terminal_error_and_skip_counts() {
        let result: ImportQueue = serde_json::from_value(json!({"jobs":[{
            "id":"test", "path":"directory", "status":"failed", "total_files":4,
            "skipped_files":1, "error":"file is unreadable", "stage":null,
            "stage_progress":null, "unexpected_future_field":true
        }]}))
        .unwrap();
        let job = &result.jobs[0];
        assert!(!job.active());
        assert!(job.retryable());
        assert_eq!(job.skipped_files, 1);
        assert_eq!(job.error.as_deref(), Some("file is unreadable"));
    }
}
