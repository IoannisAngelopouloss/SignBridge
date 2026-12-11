import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs

root = Path(SPECPATH).parent
analysis = Analysis(
    [str(root / 'src/signbridge/__main__.py')],
    pathex=[str(root / 'src')],
    binaries=collect_dynamic_libs('mediapipe', search_patterns=['*.dll', '*.dylib', '*.so', '*.so.*']),
    hiddenimports=['mediapipe.tasks.c', 'PySide6.QtMultimedia'],
    datas=[(str(root / 'LICENSE'), '.'),
           (str(root / 'src/signbridge/ui/assets'), 'signbridge/ui/assets')],
    excludes=['pytest', '_pytest'],
)
pyz = PYZ(analysis.pure)
exe = EXE(pyz, analysis.scripts, [], exclude_binaries=True, name='SignBridge',
          console=sys.platform != 'darwin', upx=False)
bundle = COLLECT(exe, analysis.binaries, analysis.datas, name='SignBridge', upx=False)
if sys.platform == 'darwin':
    app = BUNDLE(bundle, name='SignBridge.app', bundle_identifier='org.signbridge.app',
                 info_plist={'NSCameraUsageDescription': 'SignBridge uses your camera to track hand movements.'})
