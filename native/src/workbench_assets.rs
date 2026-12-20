//! Kit's default asset source only ships icons used by the components themselves.
//! Include Cephalon's Lucide icons explicitly so a pressable tool can't render blank.
use gpui_kit::{AssetSource, Result, SharedString};
use std::borrow::Cow;

gpui_kit::assets::icon_assets!(
    WorkbenchIcons,
    [
        Activity,
        BookMarked,
        BookOpen,
        ChartColumn,
        ChevronLeft,
        ChevronRight,
        Copy,
        FileText,
        FolderOpen,
        Import,
        Layers,
        MessagesSquare,
        NotebookPen,
        PanelLeft,
        PanelRight,
        Plus,
        Search,
        Settings,
        ShieldCheck,
        Square,
        SquareCheck,
        TextSearch,
        X
    ]
);

pub(crate) struct WorkbenchAssets;

impl AssetSource for WorkbenchAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        match WorkbenchIcons.load(path)? {
            Some(icon) => Ok(Some(icon)),
            None => gpui_kit::assets::Assets.load(path),
        }
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let mut all = gpui_kit::assets::Assets.list(path)?;
        all.extend(WorkbenchIcons.list(path)?);
        all.sort_unstable();
        all.dedup();
        Ok(all)
    }
}
