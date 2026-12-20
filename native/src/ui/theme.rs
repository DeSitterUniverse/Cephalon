use gpui_kit::component::theme::{Theme, ThemeMode};
use gpui_kit::App;
use std::sync::atomic::{AtomicBool, Ordering};

static GRAPHITE_THEME: AtomicBool = AtomicBool::new(true);

pub(super) fn set_graphite(graphite: bool) {
    GRAPHITE_THEME.store(graphite, Ordering::Relaxed);
}

pub(super) fn apply_to_kit(cx: &mut App) {
    Theme::change(ThemeMode::Dark, None, cx);
    let theme = Theme::global_mut(cx);
    theme.font_size = gpui_kit::px(14.);
    theme.background = bg().into();
    theme.foreground = text().into();
    theme.muted = panel_2().into();
    theme.muted_foreground = muted().into();
    theme.input = panel_2().into();
    theme.border = line().into();
    theme.ring = link().into();
    theme.accent = panel_3().into();
    theme.accent_foreground = text().into();
    theme.popover = panel().into();
    theme.popover_foreground = text().into();
    theme.list_active = panel_3().into();
    theme.list_active_border = orange().into();
    theme.button_secondary_hover = line().into();
    theme.button_secondary_active = line().into();
    theme.primary = orange().into();
    theme.button_primary_foreground = bg().into();
    theme.primary_foreground = bg().into();
    theme.button_secondary = panel_3().into();
    theme.button_secondary_foreground = text().into();
    theme.primary_hover = orange_light().into();
    theme.button_primary = orange().into();
    theme.button_primary_hover = orange_light().into();
    theme.link = link().into();
    theme.success = green().into();
    theme.warning = yellow().into();
    theme.danger = red().into();
    theme.tokens = theme.colors.into();
    Theme::sync_base(cx);
}

pub(super) fn graphite() -> bool {
    GRAPHITE_THEME.load(Ordering::Relaxed)
}

pub(super) fn bg() -> gpui_kit::Rgba {
    if graphite() {
        gpui_kit::rgb(0x10141a)
    } else {
        gpui_kit::rgb(0x000000)
    }
}

pub(super) fn panel() -> gpui_kit::Rgba {
    if graphite() {
        gpui_kit::rgb(0x151b23)
    } else {
        gpui_kit::rgb(0x020202)
    }
}

pub(super) fn panel_2() -> gpui_kit::Rgba {
    if graphite() {
        gpui_kit::rgb(0x1c242f)
    } else {
        gpui_kit::rgb(0x080808)
    }
}

pub(super) fn panel_3() -> gpui_kit::Rgba {
    if graphite() {
        gpui_kit::rgb(0x293646)
    } else {
        gpui_kit::rgb(0x121212)
    }
}

pub(super) fn line() -> gpui_kit::Rgba {
    if graphite() {
        gpui_kit::rgb(0x334254)
    } else {
        gpui_kit::rgb(0x6d6d6d)
    }
}

pub(super) fn text() -> gpui_kit::Rgba {
    if graphite() {
        gpui_kit::rgb(0xedf2f7)
    } else {
        gpui_kit::rgb(0xffffff)
    }
}

pub(super) fn muted() -> gpui_kit::Rgba {
    if graphite() {
        gpui_kit::rgb(0xbdc9d7)
    } else {
        gpui_kit::rgb(0xe0e0e0)
    }
}

pub(super) fn faint() -> gpui_kit::Rgba {
    if graphite() {
        gpui_kit::rgb(0x9faec2)
    } else {
        gpui_kit::rgb(0xc9c9c9)
    }
}

pub(super) fn orange() -> gpui_kit::Rgba {
    gpui_kit::rgb(0xffb578)
}

pub(super) fn orange_light() -> gpui_kit::Rgba {
    gpui_kit::rgb(0xffca91)
}

pub(super) fn link() -> gpui_kit::Rgba {
    if graphite() {
        gpui_kit::rgb(0x79b8ff)
    } else {
        gpui_kit::rgb(0x8fc7ff)
    }
}

pub(super) fn green() -> gpui_kit::Rgba {
    gpui_kit::rgb(0x6ee7a8)
}

pub(super) fn yellow() -> gpui_kit::Rgba {
    gpui_kit::rgb(0xe9b949)
}

pub(super) fn red() -> gpui_kit::Rgba {
    gpui_kit::rgb(0xff9087)
}
