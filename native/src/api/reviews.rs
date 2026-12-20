//! Collections are reviewed as durable backend jobs using a pinned document scope.
use super::*;
use std::collections::HashMap;

#[derive(Deserialize, Debug)]
pub(crate) struct Review {
    pub id: String,
    pub status: String,
    pub completed: usize,
    pub total: usize,
    #[serde(default)]
    pub question: String,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub rows: Vec<ReviewRow>,
}
impl Review {
    pub fn active(&self) -> bool {
        matches!(self.status.as_str(), "queued" | "running")
    }
}

#[derive(Deserialize, Debug)]
pub(crate) struct ReviewRow {
    #[serde(default)]
    pub doc_id: String,
    #[serde(default)]
    pub document_version: Option<String>,
    #[serde(default)]
    pub index_generation: Option<String>,
    pub doc_name: String,
    pub cells: HashMap<String, ReviewCell>,
}

#[derive(Deserialize, Debug)]
pub(crate) struct ReviewCell {
    pub status: String,
    #[serde(default)]
    pub evidence: Vec<SourceChunk>,
}

#[derive(Deserialize)]
struct History {
    reviews: Vec<Review>,
}

#[derive(Deserialize)]
struct Export {
    content: String,
}

#[derive(Debug)]
pub(crate) enum ReviewAction {
    Start(Vec<String>, String),
    Inspect(String),
    Cancel(String),
    Resume(String),
}

impl ApiClient {
    pub fn reviews(&self) -> Result<Vec<Review>, ApiError> {
        self.request_json::<History>(Method::GET, "/reviews", None)
            .map(|r| r.reviews)
    }
    pub fn review(&self, action: ReviewAction) -> Result<Review, ApiError> {
        match action {
            ReviewAction::Start(ids, question) => self.request_json(
                Method::POST,
                "/reviews",
                Some(json!({"document_ids":ids,"question":question})),
            ),
            ReviewAction::Inspect(id) => self.request_json(
                Method::GET,
                &format!("/reviews/{}", path_segment(&id)),
                None,
            ),
            ReviewAction::Cancel(id) => self.request_json(
                Method::POST,
                &format!("/reviews/{}/cancel", path_segment(&id)),
                None,
            ),
            ReviewAction::Resume(id) => self.request_json(
                Method::POST,
                &format!("/reviews/{}/resume", path_segment(&id)),
                None,
            ),
        }
    }
    pub fn delete_review(&self, id: &str) -> Result<Value, ApiError> {
        self.request_value(
            Method::DELETE,
            &format!("/reviews/{}", path_segment(id)),
            None,
        )
    }
    pub fn export_review(&self, id: &str, csv: bool) -> Result<String, ApiError> {
        let format = if csv { "csv" } else { "markdown" };
        self.request_json::<Export>(
            Method::GET,
            &format!("/reviews/{}/export?format={format}", path_segment(id)),
            None,
        )
        .map(|result| result.content)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reviews_keep_missing_cells_separate_from_supported_cells() {
        let review:Review=serde_json::from_value(json!({
            "id":"sample", "status":"paused","completed":1,"total":3,
            "rows":[{"doc_name":"Paper","cells":{
                "method":{"status":"sufficient","evidence":[{"doc_id":"one","snippet":"randomized"}]},
                "limitation":{"status":"missing","evidence":[]}
            }}]
        })).unwrap();
        assert!(!review.active());
        assert_eq!(
            review.rows[0].cells["method"].evidence[0].snippet,
            "randomized"
        );
        assert!(review.rows[0].cells["limitation"].evidence.is_empty());
    }
}
