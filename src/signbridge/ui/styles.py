"""Near-black graphite theme for the SignBridge capture workspace."""

from signbridge.core.constants import COLOR_BLUE

BG = "#101114"
VIEWFINDER = "#0C0D10"
SURFACE = "#17191D"
RAISED = "#202328"
BORDER = "#2B2E34"
TEXT = "#EEF0F4"
SECONDARY = "#B6BCC6"
TEXT_MUTED = "#9299A5"
ACCENT = "#80A9FF"
MONO = '"SF Mono", Consolas, "DejaVu Sans Mono", monospace'

STYLESHEET = f"""
QWidget {{ color: {TEXT}; font-size: 13px; }}
QMainWindow, QWidget#root, QDialog, QScrollArea, QWidget#inspector {{ background: {BG}; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {BORDER}; }}
QFrame#topbar {{ background: {SURFACE}; border-bottom: 1px solid {BORDER}; }}
QLabel#logo {{ font-size: 18px; font-weight: 600; }}
QLabel#version, QLabel[role="muted"] {{ color: {TEXT_MUTED}; font-size: 12px; }}
QLabel#workspaceTitle {{ font-size: 28px; font-weight: 500; }}
QLabel#statusText {{ color: {SECONDARY}; font-size: 12px; }}
QLabel#statusText[state="error"] {{ color: #F39A9F; }}
QLabel#statusText[state="ok"] {{ color: {TEXT}; }}
QLabel[role="secondary"] {{ color: {SECONDARY}; }}
QLabel[role="figure"] {{ font-family: {MONO}; font-size: 12px; }}

QFrame#panel {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; }}
QLabel#panelTitle {{ font-size: 14px; font-weight: 600; }}
QSplitter::handle {{ background: {BG}; }}
QSplitter::handle:hover {{ background: {BORDER}; }}
QScrollArea {{ border: none; }}

QPushButton {{ background: {RAISED}; border: 1px solid {BORDER}; border-radius: 8px;
              padding: 0 12px; min-height: 34px; font-weight: 500; }}
QPushButton:enabled:hover {{ background: #292D34; }}
QPushButton:enabled:pressed {{ background: {SURFACE}; }}
QPushButton:disabled {{ color: {TEXT_MUTED}; background: {SURFACE}; }}
QPushButton#primary:enabled {{ background: {COLOR_BLUE}; border-color: {COLOR_BLUE}; color: white; }}
QPushButton#primary:enabled:hover {{ background: #2059D6; }}
QPushButton#primary:enabled:pressed {{ background: #1B4BB7; }}
QPushButton#primary[mode="stop"]:enabled {{
    background: {RAISED}; border-color: {BORDER}; color: {TEXT}; }}
QPushButton#primary[mode="stop"]:enabled:hover {{ background: #292D34; }}
QPushButton#primary[mode="stop"]:enabled:pressed {{ background: {SURFACE}; }}
QPushButton#primary[mode="stop"]:enabled:focus {{ border-color: {ACCENT}; }}
QPushButton:enabled:focus, QPushButton#primary:enabled:focus,
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QTableWidget:focus {{ border: 1px solid {ACCENT}; }}
QCheckBox:focus {{ outline: 1px solid {ACCENT}; }}

QFrame#sourceSelector {{ background: {VIEWFINDER}; border: 1px solid {BORDER};
                         border-radius: 9px; }}
QPushButton#sourceSegment {{ background: transparent; border: 1px solid transparent;
                             border-radius: 7px; padding: 0 8px; min-height: 28px;
                             color: {SECONDARY}; font-weight: 500; }}
QPushButton#sourceSegment:enabled:hover {{ background: #1B1E23; color: {TEXT}; }}
QPushButton#sourceSegment:checked {{ background: {RAISED}; border-color: {BORDER};
                                      color: {TEXT}; }}
QPushButton#sourceSegment:checked:enabled:hover {{ background: #292D34; }}
QPushButton#sourceSegment:disabled {{ background: transparent; border-color: transparent;
                                      color: {TEXT_MUTED}; }}
QPushButton#sourceSegment:focus, QPushButton#sourceSegment:checked:focus {{
    border-color: {ACCENT}; }}

QTableWidget {{ background: {VIEWFINDER}; alternate-background-color: {SURFACE};
                border: 1px solid {BORDER}; border-radius: 4px;
                selection-background-color: #24395B; selection-color: {TEXT}; }}
QTableWidget::item {{ padding: 0 4px; }}
QTableWidget::item:focus {{ border: 1px solid {ACCENT}; }}
QHeaderView {{ background: {RAISED}; }}
QHeaderView::section {{ background: {RAISED}; color: {SECONDARY}; border: none;
                        border-bottom: 1px solid {BORDER}; padding: 0 4px; height: 28px; }}
QTreeWidget {{ background: {VIEWFINDER}; border: 1px solid {BORDER}; border-radius: 8px;
               selection-background-color: #24395B; selection-color: {TEXT}; }}
QTreeWidget::item {{ padding: 7px 8px; }}
QTreeWidget::item:hover {{ background: {SURFACE}; }}
QTreeWidget::item:selected {{ background: #24395B; color: {TEXT}; }}
QTreeWidget::item:disabled {{ color: {TEXT_MUTED}; }}
QTreeWidget:focus {{ border: 1px solid {ACCENT}; }}
QTabWidget::pane {{ border: none; top: 4px; }}
QTabBar::tab {{ background: {SURFACE}; color: {SECONDARY}; padding: 4px 12px;
                border: 1px solid transparent; border-radius: 8px; min-height: 20px; }}
QTabBar::tab:selected {{ background: {RAISED}; color: {ACCENT}; border-color: {BORDER}; }}
QTabBar::tab:focus {{ border-color: {ACCENT}; }}

QSpinBox, QDoubleSpinBox, QComboBox {{ background: {RAISED}; border: 1px solid {BORDER};
                border-radius: 8px; padding: 0 8px; min-height: 34px; }}
QComboBox QAbstractItemView {{ background: {RAISED}; selection-background-color: #24395B; }}
QStatusBar {{ background: {SURFACE}; color: {TEXT_MUTED}; border-top: 1px solid {BORDER}; }}
QScrollBar:vertical {{ background: {SURFACE}; width: 8px; }}
QScrollBar::handle:vertical {{ background: #444951; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
"""
