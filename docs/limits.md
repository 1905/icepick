# What Icepick cannot do

Known limits, so that nobody is surprised. Everything else about money is in [Money](#money), "Safety".

## GPUs

Icepick runs on [five tested, measured NVIDIA cards](../README.md#tested-gpus--real-world-cost) with 24 to 32 GB, and hides anything unmeasured or incompatible with the chosen model.

- **No cards with less than 24 GB.** The models would need smaller files and a much shorter context there. So Icepick does not offer cards like the
  RTX A4500 or the RTX 4000 Ada, which have 20 GB.
- **Changed and unmeasured cards are left out:** an RTX 3090 or 4090 with 48 GB, the RTX 4090D and 5090D, laptop cards, parts of a card (MIG), and cards
  we have not benchmarked yet (such as RTX PRO 5000, RTX 3090 Ti, RTX A5000, RTX A6000 and A40), as well as L4, L20, L40, L40S, A100 and RTX PRO 6000.
- **A 24 GB card is not only slower.** Qwen runs there from a smaller file (`UD-Q3_K_XL` in place of `UD-Q4_K_XL`), and the context ends at 65,536 tokens.
  With Muse it ends at 131,072. If your settings ask for more, Icepick takes the most that the card can do.
- **Some 24 GB cards have only 22.5 GB to use,** because their owner has switched on error correction (ECC). That is enough for Muse; Icepick
  leaves those cards out for Qwen.
- **Many cheap machines have too little RAM.** Qwen needs 24 GB and runs better with 48 GB, Muse needs 16 GB. What counts is the part that comes with your
  card: on a machine with four cards that is a quarter. RunPod does not list the RAM, so there Icepick asks for it when it rents.

## Muse

What [Muse-Glimmer-1.5-30B-Unbound by nokeep](https://nokeep.ai) does differently from Qwen. Measured on 24 and 25 December 2026 on one RTX 5090.
The speeds are newer, from 26 and 27 December.

- **Its thinking cannot be switched off.** Icepick starts it with as little as it can (`low`). More is possible at any time: **Reasoning** in the window,
  `icepick effort`, a variant in OpenCode, or `reasoning_effort` in a request (`medium`, `high`, `xhigh`). `none` and `off` give the least, not zero.
- **It can leave out closing tags that look like the end of a tool call,** like `</parameter> </invoke>`, when it writes a file. Only 9 of 20
  files with such tags were complete, but 60 of 60 normal files with Python, HTML and JSON.
- **It writes `<|` as `< |`** in files. For files about chat formats, take Qwen.
- **It is slower on most cards.** On an RTX 5090 it writes 510 tokens per second and Qwen 546 to 666, on an RTX PRO 4000 it is 171 against 314. Only on an
  session with twelve steps took 7 seconds, with Qwen 5. In quality no difference was seen.
- **It calls a tool a little too easily** when none of the offered ones fits.

## Pictures

Both models read pictures, on all five cards that we have measured. On an RTX 5090 each answered 13 of 14 questions about nine test pictures correctly (engine
package 0.5.1, 25 December 2026).

- **Very tall pictures can fail.** Both got the code on a page of 9,000 pixels height wrong, and Qwen made up an answer. Cut such a page into parts.
- **Small text can have wrong digits.** In a 4K picture with 14 pixel letters Muse read 4828 in place of 4820.
- **Only pictures.** Sound, video and other files do not reach the model. A short sentence takes their place.

## Money

- **Vast has no time limit of its own.** At Lium the provider deletes the GPU at its hard end, at RunPod it stops it. At Vast only our
  program on the machine ends it, after the idle time or at the hard end. If that program or the machine hangs while Icepick is closed,
  the GPU costs money until somebody stops it.
- **An engine that crashes is started again on the same GPU,** three times in ten minutes at most. Then the GPU stops. Reading the conversation once more
  takes a few seconds, because the engine has forgotten it.
- **An engine that gives no numbers and shows no work** keeps its GPU for one more idle time, because nobody can prove that it was idle. So such a GPU can
  cost up to twice the idle time after the last request.
- **A spending limit works only while Icepick runs.** If it is closed or the computer sleeps, nobody stops the GPU at the limit. Then only the idle time and
  the hard end count.
- **A spending limit counts what this Icepick rented,** with the prices that the provider names. Another computer, other programs in the same account and
  taxes are not in it. The stop takes some seconds, so the last cent can go over the limit.
- **A session that ended while nobody looked** counts with the most that it can have cost, also for a spending limit. If your computer slept and the GPU
  is gone when it wakes up, that is until the hard end on Lium, and until two minutes after the idle time on RunPod and Vast, where the GPU stops itself.
- **RunPod takes no highest price with a rent request.** Icepick compares the first price that RunPod names, in the answer or a moment later in its list,
  and gives the GPU back at once if it is more than a cent dearer than the offer. That can cost a few cents.
- **A rent request without an answer** is looked for until three minutes after it was sent. No provider says how late a GPU can still
  appear. If the program crashed in between and the GPU appears even later, the next launch finds it, and the hard end counts.
- **A provider that does not answer does not hold up a start** for more than ten seconds. If a GPU is on there that Icepick has no note
  of, two GPUs are on until it answers. The window and `icepick status` name that provider as long as nobody knows.
- **A key of another account** cannot show or stop a GPU. Icepick then says that it may still cost money, until its hard end is over or
  until you say that you have looked and it is gone.
- **A GPU that you rename on the website of the provider** cannot be stopped by Icepick any more, because it only deletes what has its name. Icepick says
  that it still costs money, and starts no other GPU until you have deleted it there or said `icepick down --forget`.
- **Only a computer that is awake stops an idle GPU** on Lium. Icepick keeps the computer awake while a GPU is on. The display may go
  dark, and a lid that is closed wins. On Linux the window asks the desktop for that, and `icepick` in the terminal asks systemd
  (`systemd-inhibit`). Not every desktop listens to systemd.
- **When you log off from Windows or shut it down,** nobody can answer a question any more, so Icepick stops the GPU by itself. Windows gives it
  about five seconds for that. If the provider is slower, or if the power fails, the program on the machine ends the GPU after the idle time.
- **Two computers with the same account** see the GPU of each other as "still on". If both start in the same second, two GPUs are on.
  Both computers show that within half a minute.

## Who can read what

- **The owner of a rented machine** can read everything on it: your questions and the answers while the model works on them, the Icepick
  key and our program. Encryption ends on the machine. Your provider keys and your files are never on it.
- **Downloads need no login,** so there is none on the machine. The models come from Hugging Face, from public repositories at fixed commits,
  and each file is checked against its SHA-256. The engine comes from there too, from [the1905/icepick-core](https://huggingface.co/the1905/icepick-core):
  package 0.5.8 (115.9 MiB) for Blackwell cards, package 0.5.8-ampere-ada (147.6 MiB) for Ampere and Ada cards. Icepick knows the SHA-256 of the list of each
  package, and the list has that of each part. A wrong one ends the start.
- **Without Hugging Face no GPU starts.** If it cannot be reached from this computer, Icepick says so before it rents. A GPU that is on already keeps working.
- **The Icepick key stays the same** until you make a new one, so an owner of an earlier machine knows it. It opens nothing on your
  computer, and only the model on the GPU of now.
- **Other users of your computer** could take the port of the model (8933) while no GPU is on, and answer in its place. Tools would then
  send them your questions and the Icepick key. While a GPU is on, the port belongs to Icepick. On a computer that only you use, this
  does not matter.
- **The last questions stay in memory** while a GPU is on, so that only what is new has to travel: at most 64 MB in Icepick and 96 MB on the machine.
  Nothing of them is written to a disk or a log. In Icepick they are gone when the session ends, on the machine when it is deleted. Only a question
  with the Icepick key is kept or compared.

### GPU VPN

The proxy that sends other programs through the GPU. It is off until you switch it on.

- **It hides your address from websites, not your traffic from the machine.** The owner of the rented machine controls it and its network. They can see
  where you connect to, and read everything that is not encrypted, `http://` for example.
- **Our program on the machine writes nothing about this traffic into a log.** What the owner of the machine or their network writes down, nobody knows.
- **Only programs that you point at it use it,** and only over TCP. It is no VPN for the whole computer. UDP does not go through it.
- **It listens only on this computer** (`127.0.0.1`) and has no password. So other users and programs of this computer can use it while it is on.
- **It reaches only public addresses.** The machine refuses its own, those of private networks, and those where a cloud keeps its data about a machine.
- **Its traffic is not in your spending limits.** Some providers bill traffic, and Icepick counts only the hours and the download of the model.
- **It ends with the GPU,** and it does not keep the GPU on: only work of the model counts for the idle time. A long download through it can break off.

## Your keys
On every system the keys of the providers and the Icepick key are in `keys.vault`, an encrypted file in a folder of Icepick (on Windows in
`AppData\Local`, so a company does not carry it to other computers). The key
of this vault is random, made at the first start on your computer, and lies beside it in `vault.key`. Only your user can read both files. So a copy
of the vault alone is worth nothing, and nobody sees a key by looking into a file. It does not protect from a program that runs as your
user: that one can read both files, as it can read the keys of `ssh`. A backup of the whole folder has both files too.
On Windows the first start of 0.3.5 or newer has to be at the computer itself, not over SSH: it looks once in the Credential Manager for keys of an
earlier version, and Windows opens that only there. After that Icepick works over SSH too.
OpenCode reads the Icepick key, which works only on this computer, from a file of its own.
