"""Play a complete TavernGym game with a checkpoint, or drive a window with a vision model."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib import error, request


ROOT = Path(__file__).resolve().parents[1]
A1 = ROOT / "results" / "stage-a" / "policy.pt"
SIM_VERSION = "36.6.3.253932"
SEASON15_VERSION = "37.2.0.258741"
SEASON15_HOME = Path.home() / ".local/share/heartstone-37.2"
SHOP_KEYS = ("refresh", "freeze", "upgrade")
BOX_FIELDS = {"refresh": "RefreshBGShortcut", "freeze": "FreezeBGShortcut", "upgrade": "UpgradeBGShortcut"}
DRAGS = frozenset({"buy", "sell", "play", "move"})
PHASE_ACTIONS = {
    "hero": {"choose"},
    "recruit": DRAGS | {*SHOP_KEYS, "end", "hero_power", "click"},
    "discover": {"choose", "click"},
    "target": {"choose", "click"},
    "combat": set(),
    "lobby": set(),
    "ended": set(),
    "unknown": set(),
}
MODEL_PROMPT = """You control one seat in a Hearthstone Battlegrounds solo game. You receive a
screenshot of the current game client. Choose one action based on the visible state.
Output only a JSON object with phase and action, plus point and to when needed.
Phase values: hero, recruit, discover, target, combat, lobby, ended, unknown.
In hero or discover, choose a card. In recruit, buy, sell, play, or move are drags;
give point as the source and to as the destination. Use refresh, freeze, upgrade,
end, or hero_power for the corresponding visible action, and click for another
visible in-game interaction. In target, click the target. For a click or a named
button action, give point at the center of the intended visible target. Each point
is [x, y] with integer coordinates from 0 to 1000 across the game image, measured
from the top left. Example: {"phase":"recruit","action":"buy","point":[400,300],"to":[550,900]}.
Use wait during combat, animations, or if the screen or next action is unclear.
Use stop in the lobby, menus, or on the results screen. Never queue a game, change
settings, handle an account, or interact with a dialog outside the match. Observe
the new frame after each action. If an action appears to have failed, reassess the
state. During recruitment, build a coherent board, spend gold before ending the
turn, and consider your next combat and future turns when choosing whether to tier up.
"""


def emit(record):
    print(json.dumps(record, ensure_ascii=False, separators=(",", ":")), flush=True)


def cold_checkpoint(args, native_hash, rules):
    checkpoint = args.checkpoint.resolve()
    # A release places its manifest alongside the policy; a training run groups policies by arm.
    sibling = checkpoint.parent / "checkpoints.json"
    manifest_path = (args.checkpoint_manifest or (sibling if sibling.is_file()
                                                  else checkpoint.parents[1] / "checkpoints.json")).resolve()
    run = manifest_path.parent
    if not checkpoint.is_relative_to(run):
        raise ValueError("Checkpoint must be inside its run manifest directory")
    manifest = json.loads(manifest_path.read_bytes())
    protocol_bytes = (run / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    scope = "37.2-cold-start-only"
    if (manifest["scope"] != scope or manifest["patch"] != SEASON15_VERSION
            or manifest["native_hash"] != native_hash
            or manifest["protocol_sha256"] != hashlib.sha256(protocol_bytes).hexdigest()
            or protocol["scope"] != scope or protocol["patch"] != SEASON15_VERSION
            or protocol["native"] != native_hash or protocol["native_rule_overrides"] != rules):
        raise ValueError("Checkpoint manifest, run protocol and TavernGym build must describe the same cold-start rules")
    relative = checkpoint.relative_to(run).as_posix()
    for arm in manifest["arms"].values():
        for entry in arm.values():
            if entry["path"] == relative:
                return entry["sha256"]
    raise ValueError("Checkpoint is not a published policy in the run manifest")


def end_recruit(me):
    return {"gold": me["gold"], "tier": me["tier"], "health": me["health"], "armor": me["armor"],
            "hand_size": len(me["hand"]), "board_size": len(me["board"]),
            "total_atk_hp": sum(card["atk"] + card["hp"] for card in me["board"]),
            "board": [{k: card[k] for k in ("id", "atk", "hp", "golden")} for card in me["board"]]}


def sim(args):
    import numpy as np

    cold = args.patch == "37.2"
    if cold:
        if args.checkpoint is None:
            raise ValueError("--patch 37.2 requires --checkpoint")
        site = SEASON15_HOME / ".venv/Lib/site-packages"
        if not (site / "taverngym").is_dir():
            raise RuntimeError(f"Install the local 37.2 TavernGym build under {site}")
        sys.path.insert(0, str(site))
    elif args.checkpoint_manifest is not None:
        raise ValueError("--checkpoint-manifest requires --patch 37.2")

    import taverngym
    from evaluate_stage_a import FULL_RULES, FrozenModel, wait_for_seat

    version = SEASON15_VERSION if cold else SIM_VERSION
    if taverngym.game_version() != version:
        raise RuntimeError(f"Use the Stage A Python with TavernGym {version}; loaded {taverngym.game_version()}")
    rules = FULL_RULES
    if cold:
        from bgagent.layout import A_END

        build = taverngym.build_info()
        if not Path(build["file"]).resolve().is_relative_to(site.resolve()):
            raise RuntimeError("37.2 TavernGym was not loaded from the local season environment")
        rules = {**FULL_RULES, "timewarp_enabled": True}
        native_hash = build["source_hash"]
        checkpoint_sha = cold_checkpoint(args, native_hash, rules)
    model = FrozenModel(args.checkpoint or A1, args.device)
    if cold and model.sha256 != checkpoint_sha:
        raise ValueError("Checkpoint SHA-256 differs from the run manifest")
    if model.device.type == "cpu":
        model.torch.set_num_threads(1)
    game = taverngym.Game(seed=args.seed, config_json=json.dumps(rules))
    if cold:
        initial = json.loads(game.state_json())
        expected = {**json.loads(taverngym.default_config_json()), **rules}
        if initial["cfg"] != expected or expected["timewarp_turns"] != [6, 9]:
            raise RuntimeError("37.2 game did not apply the verified rules and Timewarp schedule")
        if initial["turn"] != 0 or len(initial["players"]) != 8 or any(
                p["previous_warband"] != [] for p in initial["players"]):
            raise RuntimeError("Expected a new lobby with eight empty previous warbands")
    filters = model.filter_type.for_model(1, model.net)
    cases = [(args.seed, args.seat)]
    index = np.array([0])
    actions = []
    rounds = {}
    while wait_for_seat(game, args.seat):
        before = json.loads(game.view(args.seat))
        action = int(model.actions([game], cases, index, filters)[0])
        if cold:
            legal = np.flatnonzero(np.frombuffer(game.legal_mask(args.seat), dtype=np.uint8)).tolist()
            if action not in legal:
                raise RuntimeError("The selected action is illegal in the 37.2 engine")
        game.step(args.seat, action)
        after = json.loads(game.view(args.seat))
        entry = {"turn": before["turn"], "phase": before["phase"], "id": action,
                 "action": taverngym.action_name(action),
                 "gold": [before["me"]["gold"], after["me"]["gold"]],
                 "tier": [before["me"]["tier"], after["me"]["tier"]]}
        if cold:
            pending = before["me"]["pending"]
            entry.update(legal_ids=legal, pending=pending["kind"] if pending else None)
            turn = before["turn"]
            if turn > 0:
                round_data = rounds.setdefault(turn, {"turn": turn, "decisions": 0, "timewarp": None,
                                                      "end_recruit": None})
                round_data["decisions"] += 1
                if entry["pending"] == "timewarp":
                    round_data["timewarp"] = "major" if pending["major"] else "minor"
                if action == A_END and pending is None:
                    round_data["end_recruit"] = end_recruit(before["me"])
        actions.append(entry)
        if args.verbose:
            emit(entry)
    placements = list(game.placements())
    if any(not 1 <= place <= game.num_players for place in placements):
        raise RuntimeError(f"Incomplete placements from TavernGym: {placements}")
    summary = {"version": version, "seed": args.seed, "seat": args.seat,
               "turns": game.turn, "placement": placements[args.seat], "placements": placements,
               "decisions": len(actions), "turn_limit_end": game.turn_limit_end,
               "truncated_combats": game.truncated_combats, "checkpoint_sha256": model.sha256}
    if cold:
        if not game.is_over() or sorted(placements) != list(range(1, 9)):
            raise RuntimeError(f"Expected a terminal eight-seat ranking: {placements}")
        if any(p["previous_warband"] != [] for p in json.loads(game.state_json())["players"]):
            raise RuntimeError("Previous warband history appeared inside a cold lobby")
        summary.update(native_hash=native_hash, rules=rules, device=str(model.device),
                       episode=0, empty_previous_warbands=8, opponent="native-script",
                       last_model_turn=max(rounds, default=0))
    if args.trace:
        payload = {**summary, "actions": actions}
        if cold:
            payload["recruit_turns"] = list(rounds.values())
        with args.trace.open("x", encoding="utf-8") as output:
            json.dump(payload, output, ensure_ascii=False, indent=2)
            output.write("\n")
    emit(summary)


def coordinate(value):
    if (not isinstance(value, list) or len(value) != 2
            or any(type(axis) is not int or not 0 <= axis <= 1000 for axis in value)):
        raise ValueError("Coordinates must be two integers from 0 to 1000")
    return tuple(value)


def validate_action(reply, shortcuts):
    if not isinstance(reply, dict) or reply.keys() - {"phase", "action", "point", "to"}:
        raise ValueError("Expected a model action object with phase, action, and optional point/to")
    phase, action = reply.get("phase"), reply.get("action")
    if not isinstance(phase, str) or phase not in PHASE_ACTIONS or not isinstance(action, str):
        raise ValueError("Invalid phase or action in model response")
    if action not in PHASE_ACTIONS[phase] and action not in ("wait", "stop"):
        raise ValueError(f"Action {action!r} is unavailable in phase {phase!r}")
    if action in {"wait", "stop"}:
        if "point" in reply or "to" in reply:
            raise ValueError("wait/stop cannot have coordinates")
        return action, None, None, None
    key = shortcuts.get(action)
    point = coordinate(reply.get("point")) if key is None or "point" in reply else None
    destination = coordinate(reply.get("to")) if action in DRAGS else None
    if action not in DRAGS and "to" in reply:
        raise ValueError("Only a drag may have a destination")
    if destination is not None and destination == point:
        raise ValueError("Drag source and destination must be different")
    return action, point, destination, key


def jpeg(image):
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=90)
    return base64.b64encode(output.getvalue()).decode("ascii")


class ModelStream:
    def __init__(self, command):
        self.command = command

    def __enter__(self):
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        creationflags=subprocess.CREATE_NO_WINDOW)
        self.worker = ThreadPoolExecutor(max_workers=1)
        return self

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait()
        self.worker.shutdown()
        self.process.stdin.close()
        self.process.stdout.close()

    def _exchange(self, payload):
        self.process.stdin.write(payload)
        self.process.stdin.flush()
        response = self.process.stdout.readline(65536)
        if not response.endswith(b"\n"):
            raise RuntimeError("The model process must return one complete JSON line per image")
        return response

    def exchange(self, payload, timeout):
        try:
            return self.worker.submit(self._exchange, payload).result(timeout=timeout)
        except TimeoutError as exc:
            raise RuntimeError(f"Model stream exceeded {timeout:g} seconds") from exc


def model_action(args, image, previous, has_shortcuts, stream=None):
    prompt = MODEL_PROMPT
    if previous is not None:
        prompt += "\nPrevious action or status: " + json.dumps(previous, ensure_ascii=False)
    if has_shortcuts:
        prompt += "\nA named shop action may be executed through a configured shortcut."
    encoded = jpeg(image)
    if args.ollama_model:
        payload = {"model": args.ollama_model, "stream": False, "think": False,
                   "format": "json", "options": {"temperature": 0, "num_predict": 192},
                   "messages": [{"role": "user", "content": prompt, "images": [encoded]}]}
        req = request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
        try:
            opener = request.build_opener(request.ProxyHandler({}))
            with opener.open(req, timeout=args.model_timeout) as response:
                return json.loads(json.load(response)["message"]["content"])
        except (error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Ollama request failed for {args.ollama_model}: {exc}") from exc

    packet = {"prompt": prompt, "width": image.width, "height": image.height,
              "image_jpeg_base64": encoded, "previous": previous}
    payload = (json.dumps(packet) + "\n").encode()
    if stream is not None:
        return json.loads(stream.exchange(payload, args.model_timeout))
    cmd = [args.model_command, *args.model_arg]
    try:
        result = subprocess.run(cmd, input=payload, capture_output=True, check=True,
                                timeout=args.model_timeout, creationflags=subprocess.CREATE_NO_WINDOW)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Model command failed with exit code {exc.returncode}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Model command exceeded {args.model_timeout:g} seconds") from exc
    return json.loads(result.stdout)


def changed_scene(before, after, *points):
    """Reject large frame changes or a changed region around a proposed input."""
    from PIL import ImageChops

    if before.size != after.size:
        return True

    def changed_fraction(first, second, sample_size):
        difference = ImageChops.difference(first.resize(sample_size).convert("RGB"),
                                          second.resize(sample_size).convert("RGB"))
        red, green, blue = difference.split()
        peak = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        return sum(peak.histogram()[41:]) / math.prod(sample_size)

    if changed_fraction(before, after, (64, 36)) > 0.13:
        return True
    width, height = before.size
    for point in points:
        if point is None:
            continue
        x, y = round(point[0] * (width - 1) / 1000), round(point[1] * (height - 1) / 1000)
        rect = (max(0, x - width // 30), max(0, y - height // 20),
                min(width, x + width // 30 + 1), min(height, y + height // 20 + 1))
        if changed_fraction(before.crop(rect), after.crop(rect), (18, 18)) > 0.32:
            return True
    return False


def elapsed_ms(start):
    return round((time.perf_counter() - start) * 1000, 2)


def client(args, target_exe="Hearthstone.exe"):
    from battlegrounds_window import ClientWindow, key_code

    shortcut_settings = {}
    if args.box:
        config_path = Path(os.environ["APPDATA"]) / "hsang" / "hsa.config"
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("Invalid NetEase box configuration")
        shortcut_settings = {name: config[field] for name, field in BOX_FIELDS.items() if config.get(field)}
    for name in SHOP_KEYS:
        explicit = getattr(args, f"box_{name}")
        if explicit is not None:
            shortcut_settings[name] = explicit
    if any(not isinstance(value, str) for value in shortcut_settings.values()):
        raise ValueError("Invalid shortcut in the box configuration")
    shortcuts = {name: key_code(key) for name, key in shortcut_settings.items()}
    if len(set(shortcuts.values())) != len(shortcuts):
        raise ValueError("Assign a distinct box shortcut to each operation")
    if args.execute and args.capture:
        raise ValueError("--execute requires a model. --capture only saves the current image.")
    if (args.model_arg or args.model_stream) and not args.model_command:
        raise ValueError("--model-arg and --model-stream require --model-command")
    print(f"Focus {target_exe} within {args.focus_seconds:g}s. F12 stops input.", flush=True)
    time.sleep(args.focus_seconds)
    previous = None
    worker = ModelStream([args.model_command, *args.model_arg]) if args.model_stream else nullcontext()
    with ClientWindow(target_exe) as game, worker as stream:
        if args.capture:
            _, image = game.capture()
            with args.capture.open("xb") as file:
                image.save(file, format="PNG")
            emit({"status": "captured", "path": str(args.capture), "size": image.size})
            return
        for step in range(1, (args.steps if args.execute else 1) + 1):
            observed_at = time.perf_counter()
            bounds, image = game.capture()
            timings = {"capture": elapsed_ms(observed_at)}
            started = time.perf_counter()
            reply = model_action(args, image, previous, bool(shortcuts), stream)
            decided_at = time.perf_counter()
            timings["model"] = round((decided_at - started) * 1000, 2)
            game.check_focus()
            action, point, destination, key = validate_action(reply, shortcuts)
            previous = {"step": step, **reply}
            if action == "stop" or reply["phase"] in ("ended", "lobby"):
                emit({**previous, "status": "stopped", "timings_ms": timings})
                return
            if not args.execute:
                planned = {**previous, "status": "preview", "timings_ms": timings}
                if action != "wait":
                    planned["driver"] = "box_key" if key is not None else "mouse"
                emit(planned)
                return
            if action == "wait":
                time.sleep(max(args.settle, 0.45))
                continue

            current_bounds, current = game.capture()
            if current_bounds != bounds:
                raise RuntimeError("Client size or position changed during inference")
            stale = changed_scene(image, current, point, destination)
            timings["recheck"] = elapsed_ms(decided_at)
            if stale:
                previous["status"] = "frame_changed"
                emit({**previous, "timings_ms": timings})
                continue
            started = time.perf_counter()
            game.apply(bounds, point, destination, key)
            timings["input"] = elapsed_ms(started)
            timings["decision_to_input_done"] = elapsed_ms(decided_at)
            previous["status"] = "sent"
            previous["driver"] = "box_key" if key is not None else "mouse"
            emit({**previous, "timings_ms": timings})
            time.sleep(args.settle)
    emit({"status": "step_limit", "steps": args.steps})


def nonnegative(text):
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("Expected a finite number greater than or equal to zero")
    return value


def main(argv=None, target_exe="Hearthstone.exe"):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    local = sub.add_parser("sim", help="run a checkpoint against seven local scripted opponents")
    local.add_argument("--patch", choices=("36.6.3", "37.2"), default="36.6.3")
    local.add_argument("--checkpoint", type=Path, help="policy to load (defaults to A1 on 36.6.3)")
    local.add_argument("--checkpoint-manifest", type=Path,
                       help="37.2 checkpoints.json (defaults to the run directory above the policy's arm)")
    local.add_argument("--seed", type=int, default=4070)
    local.add_argument("--seat", type=int, choices=range(8), default=0)
    local.add_argument("--device", default="cpu")
    local.add_argument("--trace", type=Path, help="create a new JSON file containing model decisions")
    local.add_argument("--verbose", action="store_true", help="print every model decision")

    windows = sub.add_parser("client", help="capture or operate a foreground Windows client")
    provider = windows.add_mutually_exclusive_group(required=True)
    provider.add_argument("--capture", type=Path, help="save a PNG to a new file")
    provider.add_argument("--ollama-model", help="vision model available in local Ollama")
    provider.add_argument("--model-command", help="executable for a custom vision model wrapper")
    windows.add_argument("--model-arg", action="append", default=[], help="repeat to pass wrapper arguments")
    windows.add_argument("--model-stream", action="store_true", help="reuse a JSON Lines model process")
    windows.add_argument("--execute", action="store_true", help="enable input in an authorized test session")
    windows.add_argument("--focus-seconds", type=nonnegative, default=4)
    windows.add_argument("--settle", type=nonnegative, default=0.18)
    windows.add_argument("--steps", type=int, default=500, help="maximum number of model requests")
    windows.add_argument("--model-timeout", type=nonnegative, default=20)
    windows.add_argument("--box", action="store_true", help="read three shortcut settings from the NetEase box")
    for name in SHOP_KEYS:
        windows.add_argument(f"--box-{name}", help=f"shortcut configured in the box for {name}")
    args = parser.parse_args(argv)
    try:
        if args.mode == "sim":
            if not 0 <= args.seed < 2**64:
                raise ValueError("--seed must be an unsigned 64-bit integer")
            sim(args)
        else:
            if args.steps < 1 or args.model_timeout <= 0:
                raise ValueError("--steps and --model-timeout must be positive")
            client(args, target_exe)
    except (KeyboardInterrupt, InterruptedError):
        emit({"status": "interrupted"})
        return 130
    except (OSError, ValueError, RuntimeError, LookupError) as exc:
        parser.exit(1, f"Stopped: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
