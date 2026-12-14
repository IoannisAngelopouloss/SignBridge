import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs

root = Path(SPECPATH).parent
icon_path = root / 'assets' / 'icons'

analysis = Analysis(
    [str(root / 'src/signbridge/__main__.py')],
    pathex=[str(root / 'src')],
    binaries=collect_dynamic_libs(
        'mediapipe',
        search_patterns=['*.dll', '*.dylib', '*.so', '*.so.*'],
    ),
    hiddenimports=[
        'mediapipe.tasks.c',
        'PySide6.QtMultimedia',
    ],
    datas=[
        (str(root / 'LICENSE'), '.'),
        (
            str(root / 'src' / 'signbridge' / 'ui' / 'assets'),
            'signbridge/ui/assets',
        ),
    ] + [
        (str(root / 'assets' / 'models' / filename), 'assets/models')
        for filename in ('hand_landmarker.task', 'pose_landmarker_lite.task', 'face_landmarker.task')
    ],
    excludes=['pytest', '_pytest'],
)

pyz = PYZ(analysis.pure)

exe = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name='SignBridge',
    console=sys.platform != 'darwin',
    icon=str(icon_path / 'SignBridge.ico') if sys.platform == 'win32' else None,
    upx=False,
)

bundle = COLLECT(
    exe,
    analysis.binaries,
    analysis.datas,
    name='SignBridge',
    upx=False,
)

if sys.platform == 'darwin':
    app = BUNDLE(
        bundle,
        name='SignBridge.app',
        icon=str(icon_path / 'SignBridge.icns'),
        bundle_identifier='org.signbridge.app',
        info_plist={
            'NSCameraUsageDescription':
                'SignBridge uses your camera to track hand, body and facial movements.'
        },
    )
