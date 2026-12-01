# Hoverville: voice script

The narration for `no_walking.mp4` (about 45 seconds). Read it like a TikTok storyteller: quick, confident and a little dramatic.

| # | Line | How to say it |
|---|------|---------------|
| 00 | In this town, gravity turns off every time someone walks. | Hook. Big energy, and hit "walks". |
| 01 | So nobody walks. Ever. | Short beat before "Ever." |
| 02 | Everyone rides flying cars and planes to literally everything. | Fast, like it's totally normal. |
| 03 | The one rule: Never walk. | Serious, like a warning sign. |
| 04 | Thirty years. Zero steps. | Pause between the two. |
| 05 | Then one guy, Gary, wanted his mail. | Slow down a little on "Gary". |
| 06 | He looked left. He looked right. And took one step. | Suspense. Pause after each sentence. |
| 07 | Gravity off. | Short and punchy. |
| 08 | Flying cars are built to fight gravity. With no gravity, they shoot into space. | Explainer voice, speed up at the end. |
| 09 | Planes. Cars. The mayor. | Three quick hits with a pause after each. |
| 10 | Gravity came back. Everyone fell. Gary took another step. | Deadpan. |
| 11 | Off. On. Off. On. Gary thinks it's a game. | "Off / On" about half a second apart, like a beat. |
| 12 | The mayor yelled, arrest him! But arresting him means walking. So nobody can touch him. | Shout "arrest him!", then smug. |
| 13 | Gary is now the mayor. The only guy in town allowed to walk. | Proud, like a trailer. |
| 14 | Follow for part two. Comment what Gary breaks next. | Outro. |

The same script as plain text, for pasting into a text-to-speech site:

```
In this town, gravity turns off every time someone walks.
So nobody walks. Ever.
Everyone rides flying cars and planes to literally everything.
The one rule: Never walk.
Thirty years. Zero steps.
Then one guy, Gary, wanted his mail.
He looked left. He looked right. And took one step.
Gravity off.
Flying cars are built to fight gravity. With no gravity, they shoot into space.
Planes. Cars. The mayor.
Gravity came back. Everyone fell. Gary took another step.
Off. On. Off. On. Gary thinks it's a game.
The mayor yelled, arrest him! But arresting him means walking. So nobody can touch him.
Gary is now the mayor. The only guy in town allowed to walk.
Follow for part two. Comment what Gary breaks next.
```

`python3 make_video.py --script` prints the same lines.

## Getting your voice into the video

Put your audio in `no_walking/voice/`. Any common format works: mp3, wav, m4a, ogg, flac, aac, opus, webm, mp4 or mov. There are two ways to do it:

- **One file per line:** name the files `line00.mp3`, `line01.mp3`, … up to `line14.mp3`. A line you skip falls back to the text-to-speech voice.
- **One full take:** read the whole script in one go with about a one-second pause between lines, and leave that as the only audio file in the folder. The generator splits it at the pauses and prints where it cut.

Then render:

```
python3 make_video.py
```

To use audio from another folder, run `VOICE_DIR=/path/to/folder python3 make_video.py` instead.

### Tips

- Pause briefly between sentences inside a line. The captions switch on those pauses, so "Off. On. Off. On." needs a small gap after each word.
- Silence at the start and end of a clip gets trimmed, and quiet or loud lines are levelled, so you don't need to edit them.
- Talk at whatever speed feels right. The whole video stretches or shrinks to match your timing.
