"""Lightweight Japanese / English UI localization helper."""

TRANSLATIONS: dict[str, dict[str, str]] = {
    "ja": {
        "menu_file": "ファイル(&F)",
        "menu_lang": "言語 / Language",
        "menu_help": "ヘルプ(&H)",
        "act_new": "新規 3-Way デフォルト",
        "act_open": "プロジェクトを開く...",
        "act_save": "保存",
        "act_save_as": "名前を付けて保存...",
        "act_spice": "SPICE ネットリスト出力 (.cir)...",
        "act_bom": "BOM 部品表出力 (.csv)...",
        "act_fr": "シミュレーション FR/Z 出力 (.txt)...",
        "act_about": "IEM Designer について",
        "tab_drivers": "1. ドライバ",
        "tab_optimize": "2. 最適化",
        "tab_measure": "3. 測定・試聴",
        "tab_shell": "4. シェル",
        "top_plot": "上段プロット:",
        "bot_plot": "下段プロット:",
        "btn_snap_a": "A案スナップショット保存",
        "btn_clear_a": "A案クリア",
        "msg_drop_hint": "ヒント: .step/.stl / .iem.json / .csv/.txt をウィンドウへドラッグ＆ドロップできます。",
    },
    "en": {
        "menu_file": "&File",
        "menu_lang": "&Language / 言語",
        "menu_help": "&Help",
        "act_new": "New Default 3-Way",
        "act_open": "Open Project...",
        "act_save": "Save",
        "act_save_as": "Save As...",
        "act_spice": "Export SPICE (.cir)...",
        "act_bom": "Export BOM (.csv)...",
        "act_fr": "Export Simulated FR/Z (.txt)...",
        "act_about": "About IEM Designer",
        "tab_drivers": "1. Drivers",
        "tab_optimize": "2. Optimize",
        "tab_measure": "3. Measure",
        "tab_shell": "4. Shell",
        "top_plot": "Top Plot:",
        "bot_plot": "Bottom Plot:",
        "btn_snap_a": "Snapshot A",
        "btn_clear_a": "Clear A",
        "msg_drop_hint": "Tip: Drag & drop .step/.stl, .iem.json, or .csv/.txt files onto this window.",
    },
}


def tr(key: str, lang: str = "ja") -> str:
    """Return localized string for `key` in `lang` ('ja' or 'en')."""
    table = TRANSLATIONS.get(lang, TRANSLATIONS["en"])
    return table.get(key, TRANSLATIONS["en"].get(key, key))
