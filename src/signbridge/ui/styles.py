"""Dark navy theme (Qt style sheet) using the SignBridge palette."""

from signbridge.core.constants import COLOR_BLUE, COLOR_CYAN, COLOR_NAVY

BG = COLOR_NAVY
SURFACE = "#111A2E"
SURFACE_ALT = "#16213A"
BORDER = "#22304D"
TEXT = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
OK = "#34D399"
WARN = "#F59E0B"
ERR = "#F87171"

STYLESHEET = f"""
* {{ color: {TEXT}; font-size: 13px; }}
QMainWindow, QWidget#root {{ background: {BG}; }}
QWidget {{ background: transparent; }}
QToolTip {{ background: {SURFACE_ALT}; color: {TEXT}; border: 1px solid {BORDER}; }}

QFrame#topbar {{ background: {SURFACE}; border-bottom: 1px solid {BORDER}; }}
QLabel#logo {{ font-size: 20px; font-weight: 700; }}
QLabel#version {{ color: {TEXT_MUTED}; border: 1px solid {BORDER}; border-radius: 9px;
                  padding: 1px 8px; font-size: 11px; }}

QLabel#pill {{ background: {SURFACE_ALT}; border: 1px solid {BORDER}; border-radius: 12px;
               padding: 3px 12px; color: {TEXT_MUTED}; }}
QLabel#pill[state="ok"] {{ color: {OK}; border-color: {OK}; }}
QLabel#pill[state="warn"] {{ color: {WARN}; border-color: {WARN}; }}
QLabel#pill[state="error"] {{ color: {ERR}; border-color: {ERR}; }}
QLabel#pill[state="active"] {{ color: {COLOR_CYAN}; border-color: {COLOR_CYAN}; }}

QGroupBox {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px;
             margin-top: 14px; padding: 14px 10px 10px 10px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 6px;
                    color: {COLOR_CYAN}; background: {BG}; }}

QPushButton {{ background: {SURFACE_ALT}; border: 1px solid {BORDER}; border-radius: 8px;
               padding: 7px 14px; font-weight: 600; }}
QPushButton:hover {{ border-color: {COLOR_BLUE}; }}
QPushButton:pressed {{ background: {BORDER}; }}
QPushButton:disabled {{ color: #4B5870; border-color: {SURFACE_ALT}; }}
QPushButton#primary {{ background: {COLOR_BLUE}; border-color: {COLOR_BLUE}; }}
QPushButton#primary:hover {{ background: #3B74F0; }}
QPushButton#primary:disabled {{ background: #1B2A55; color: #4B5870; border-color: #1B2A55; }}
QPushButton#danger {{ border-color: #7F1D1D; }}
QPushButton#danger:enabled:hover {{ background: #7F1D1D; }}

QTableWidget {{ background: {SURFACE}; alternate-background-color: {SURFACE_ALT};
                border: 1px solid {BORDER}; gridline-color: {BORDER};
                font-family: Menlo, Consolas, "DejaVu Sans Mono", monospace; font-size: 12px; }}
QHeaderView::section {{ background: {SURFACE_ALT}; color: {TEXT_MUTED}; border: none;
                        border-bottom: 1px solid {BORDER}; padding: 4px; font-weight: 600; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 6px; }}
QTabBar::tab {{ background: {SURFACE}; padding: 6px 16px; border: 1px solid {BORDER};
                border-bottom: none; border-top-left-radius: 6px; border-top-right-radius: 6px; }}
QTabBar::tab:selected {{ background: {SURFACE_ALT}; color: {COLOR_CYAN}; }}

QSpinBox, QDoubleSpinBox, QComboBox {{ background: {SURFACE_ALT}; border: 1px solid {BORDER};
                border-radius: 6px; padding: 4px 8px; min-height: 22px; }}
QDialog {{ background: {BG}; }}
QStatusBar {{ background: {SURFACE}; color: {TEXT_MUTED}; border-top: 1px solid {BORDER}; }}
QScrollArea {{ border: none; }}
QScrollBar:vertical {{ background: {BG}; width: 10px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 5px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QLabel[role="value"] {{ font-weight: 600; }}
QLabel[role="muted"] {{ color: {TEXT_MUTED}; }}
"""
