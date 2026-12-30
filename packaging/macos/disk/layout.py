"""Writes where things are in the window of the disk image: Icepick.DS_Store, and IcepickDev.DS_Store for Icepick Dev.

Run it after a change here and commit the results. Needs two small packages, only for this:
    uv run --with ds_store==1.3.4 --with mac_alias==2.2.4 packaging/macos/disk/layout.py
The numbers are those of background.png, see draw.py. Finder writes names in black on every picture, also in the dark mode of the Mac,
so they stand on the pale ice. Firefox makes its disk image on Linux in the same way, with a file like this one.
"""

import datetime
import struct
from pathlib import Path

from ds_store import DSStore
from mac_alias import Alias, Bookmark
from mac_alias import bookmark as b
from mac_alias.alias import (
    ALIAS_EJECTABLE_DISK,
    ALIAS_HFS_VOLUME_SIGNATURE,
    ALIAS_KIND_FILE,
    TargetInfo,
    VolumeInfo,
)

HERE = Path(__file__).parent
SIZE, ICON = (680, 404), 128
TITLE = 28  # the bar with the name of the window counts as a part of it
APP, FOLDER, LINE = 168, 512, 232
PICTURE = ".background/background.png"
MADE = datetime.datetime(2026, 12, 24, tzinfo=datetime.UTC)


def alias(disk):
    """The picture, as the Finder names it since the first Mac. The name of the disk and the path count, the numbers of the files do not."""
    volume = VolumeInfo(disk, MADE, ALIAS_HFS_VOLUME_SIGNATURE, ALIAS_EJECTABLE_DISK, 0, b"\0\0", posix_path=f"/Volumes/{disk}")
    folder, name = PICTURE.split("/")
    target = TargetInfo(ALIAS_KIND_FILE, name, 0, 0, MADE, b"\0\0\0\0", b"\0\0\0\0", folder_name=folder,
                        carbon_path=f"{disk}:{folder}:\0{name}", posix_path=f"/{PICTURE}")
    return Alias(volume=volume, target=target)


def bookmark(disk):
    """The same for newer systems, which look here first."""
    regular_file, on_a_disk = struct.pack("<QQQ", 1, 0x0F, 0), struct.pack("<QQQ", 0x81, 0x13EF, 0)
    return Bookmark([(1, {
        b.kBookmarkPath: ["Volumes", disk, *PICTURE.split("/")],
        b.kBookmarkFileCreationDate: MADE,
        b.kBookmarkFileProperties: b.Data(regular_file),
        b.kBookmarkContainingFolder: 2,
        b.kBookmarkVolumePath: f"/Volumes/{disk}",
        b.kBookmarkVolumeIsRoot: False,
        b.kBookmarkVolumeURL: b.URL(f"file:///Volumes/{disk.replace(' ', '%20')}/"),
        b.kBookmarkVolumeName: disk,
        b.kBookmarkVolumeCreationDate: MADE,
        b.kBookmarkVolumeProperties: b.Data(on_a_disk),
        b.kBookmarkCreationOptions: 512,
        b.kBookmarkWasFileReference: True,
        b.kBookmarkUserName: "unknown",
        b.kBookmarkUID: 99,
    })])


def write(name, file):
    file.unlink(missing_ok=True)
    with DSStore.open(str(file), "w+") as store:
        window = store["."]
        window["vSrn"] = ("long", 1)
        window["bwsp"] = {
            "WindowBounds": f"{{{{240, 200}}, {{{SIZE[0]}, {SIZE[1] + TITLE}}}}}",
            "ContainerShowSidebar": False, "ShowPathbar": False, "ShowSidebar": False, "ShowStatusBar": False, "ShowTabView": False, "ShowToolbar": False,
        }  # fmt: skip
        window["icvp"] = {
            "viewOptionsVersion": 1, "backgroundType": 2, "backgroundImageAlias": alias(name).to_bytes(),
            "backgroundColorRed": 1.0, "backgroundColorGreen": 1.0, "backgroundColorBlue": 1.0,
            "arrangeBy": "none", "gridOffsetX": 0.0, "gridOffsetY": 0.0, "gridSpacing": 100.0,
            "iconSize": float(ICON), "labelOnBottom": True, "showIconPreview": True, "showItemInfo": False, "textSize": 12.0,
        }  # fmt: skip
        window["pBBk"] = bookmark(name)
        store[f"{name}.app"]["Iloc"] = (APP, LINE)
        store["Applications"]["Iloc"] = (FOLDER, LINE)
        # Who lets the Finder show hidden files has them below the window, and not on the picture.
        for i, hidden in enumerate((".background", ".DS_Store", ".VolumeIcon.icns")):
            store[hidden]["Iloc"] = (APP + i * 172, 700)


write("Icepick", HERE / "Icepick.DS_Store")
write("Icepick Dev", HERE / "IcepickDev.DS_Store")
