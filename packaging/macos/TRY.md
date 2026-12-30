# What to try on a Mac

Nobody can do this on a Linux build host. It takes about 20 minutes, and only the last part rents a GPU.
Right means: what stands behind the arrow happens. Write down everything else, with a picture.

## Before
- Unpack `Icepick-<version>-mac-arm64.zip` (Intel: `-mac-x86_64.zip`), move `Icepick.app` to Applications and open it.
  → The window opens. If the Mac refuses (the zip came through a browser): System Settings, Privacy & Security, "Open Anyway".
- In a terminal: `codesign -dv --verbose=2 /Applications/Icepick.app` → `flags=0x10002(adhoc,runtime)`.
- `codesign --verify --deep --strict /Applications/Icepick.app` → no output.

- `curl -fsSL https://github.com/1905/icepick/releases/latest/download/install-mac.sh | bash`, after the app has quit (from the first release after 0.4.0 on, for Icepick Dev with
  `/dev/`) → the app opens without a question, and `icepick --version` in a new terminal says the same version.
- Open the disk image → the window shows the mountain, the app at the left, Applications at the right, both names readable on the ice, no bar to scroll.
  The same with a dark Mac. Pull the app onto Applications → it is there, and opens.

## Keys
1. The first start on a Mac that never had Icepick → no question about a keychain, ever. The same after an update.
2. The first start after 0.3.3 or older → the Mac asks for the keychain, once for each key, and never again. With "Deny" the window opens too, and the
   providers have to be connected again.
3. `/Applications/Icepick.app/Contents/MacOS/icepick status` while the app is closed → no question either.

## Menu bar
4. Three pieces of ice with "Off" → they have the color of the other items, in a light and in a dark menu bar.
5. Click the item → a menu of the system opens below it, in a light and in a dark menu bar. Click again, click anywhere else or press Escape → it closes.
   Compare it with the mock: first line strong, the others smaller and gray, a small line below "Start GPU" and below each GPU, one check at the model.
6. Leave it open while a clock runs in it ("Stops in …", "on for …") → the numbers go on, nothing jumps and the menu does not get wider or narrower.
7. The mouse on "GPU" → the second menu with up to six GPUs. Choose one that has no check → open the menu again: "Start GPU" names it, and the check is there.
   In the window the same one is chosen. The other way round too: pick one in the window, then look at the menu.
8. Hide Icepick with Cmd+H. Click the item → the menu comes, and the window stays hidden. "Open Icepick" → the window comes to the front.
9. Bring another program to the front, over the window. Item, "Open Icepick" → the window lies over the other program and has the keyboard.
10. Minimize the window into the Dock. Item, "Open Icepick" → it comes out again. The same with a click on the Dock icon.
11. With a second display: click the item there → the menu opens on that display.
12. With the menu open: Cmd+, → the settings. Cmd+Q → Icepick quits. "Copy Base URL", then paste somewhere → `http://127.0.0.1:8933/v1`.

## Window and menu
13. Move and resize the window, quit, open → it is where it was. Unplug the display it was on → it opens on the other one.
14. Icepick, About → name, version, icon, one line about licenses. Settings, General, Open-source licenses → the text file opens.
15. In a text field: Cmd+A, C, X, V, Z, and the same from the Edit menu.
16. System settings, Accessibility, Display, Reduce motion → within a second nothing moves in the window and in the menu bar.

## Update (needs a newer release than the installed one)
A. Open Icepick with the network on and wait about a minute → a line on every page: "Version … is ready". Quit, open again → the window comes with
   the new version (Settings, General, About). No question about a keychain, unless the old version was 0.3.3 or older. A second icon in the Dock may jump
   for a moment.
B. `xattr -r /Applications/Icepick.app | grep quarantine` → no output. `codesign --verify --deep --strict /Applications/Icepick.app` → no output.
   `ls -A /Applications | grep icepick-` → no output.
C. Instead of quitting, press "Restart now" → the window goes away and comes back with the new version.
D. Unpack the zip from a browser and open the app right in Downloads, without moving it → the line says "Move Icepick to Applications".
E. If something goes wrong: the old version must open again. `~/Library/Application Support/Icepick/icepick.log` and `update/note.json` beside it say why.

## With a GPU (costs money, so only the owner of the account)
17. Start one → pieces of ice fade one after the other, then a percentage, then "On". Leave the menu open meanwhile:
    "Start GPU" becomes "Cancel Start…" and then "Stop GPU…", the choice of the model and the GPUs go, and the rows below them stay whole.
    "Stop GPU…" → the window comes with the question, also if it was closed. Nothing stops before the answer.
18. `pmset -g assertions | grep -i icepick` → one line with "A rented GPU is on" while it is on, none after the stop. The display may go dark.
19. Close the window → the item stays. Dock icon, right click, Quit → the window comes with "GPU is still running". Cancel → all goes on.
    The same when you log out: the Mac waits.
20. Before another start switch on Settings, General, "GPU VPN proxy" → while the GPU is on, its page has a card "GPU VPN". "Use in apps" → a sheet with five rows.
    Copy "Verify exit IP" and run it in a terminal → an address that is not yours. After the stop the same command fails.
21. "Stop GPU and quit" → "Stopping", and the program ends only when the provider has confirmed. Look at the website of the provider: no pod.
