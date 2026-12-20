use gpui_kit::{px, Pixels};

/// Reserve at least 540 logical pixels for the reading column. Secondary
/// surfaces become drawers when docking them would crowd the composer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LayoutMode {
    Wide,
    Medium,
    Narrow,
}

pub(crate) fn layout_mode(width: Pixels) -> LayoutMode {
    if width < px(970.) {
        LayoutMode::Narrow
    } else if width < px(1330.) {
        LayoutMode::Medium
    } else {
        LayoutMode::Wide
    }
}

pub(crate) fn compact_navigation(width: Pixels) -> bool {
    width < px(1360.)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn breakpoint_boundaries_keep_secondary_panels_reachable() {
        for width in [760., 960., 969.] {
            assert_eq!(layout_mode(px(width)), LayoutMode::Narrow);
        }
        for width in [970., 1180., 1329.] {
            assert_eq!(layout_mode(px(width)), LayoutMode::Medium);
        }
        for width in [1330., 1366., 1660., 1920.] {
            assert_eq!(layout_mode(px(width)), LayoutMode::Wide);
        }
        assert!(compact_navigation(px(1359.)));
        assert!(!compact_navigation(px(1360.)));
    }
}
