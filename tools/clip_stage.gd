extends Node3D
## Plays every use of a clip through the game's own classes (Set4Pilot, Set4Hold, FuneralFigure, IsoCue, AwardsSalute), in a private
## copy of the game's public source. Writes the bone poses of each frame, or shows the figures side by side for a film. Never part of the mod.
## godot --path STAGE --fixed-fps 30 res://clip_stage.tscn -- --job=JOB.json      (written and started by tools/clip_run.py)

const UAL := {"ual": "res://assets/quaternius/ual/UAL1_Standard.glb", "ual2": "res://assets/quaternius/ual2/UAL2.glb", "hand": "res://assets/quaternius/hand/UAL_Hand.glb",
	"smoke": "res://assets/quaternius/hand/UAL_Smoke.glb", "drill": "res://assets/quaternius/hand/UAL_Drill.glb"}
var DT := 1.0 / 30.0
const SEAT_UNDER := 0.085  # (Chibi.SEAT_UNDER)
var job := {}
var keep := []  # (libraries in place of the game's: held, or the game loads its own again)
var figs := []
var world: Node3D
var title: Label
var note: Label


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--job="):
			job = JSON.parse_string(FileAccess.get_file_as_string(a.substr(6)))
	DT = 1.0 / float(job.get("fps", 30))
	world = Node3D.new()
	add_child(world)
	if job["mode"] == "film":
		_studio()
	elif job["mode"] == "reel":
		_reel_studio()
	for part in job.get("jobs", [job]):
		var mode: String = job["mode"]
		job = part
		job["mode"] = mode
		_warm_old()
		_swap()
		await get_tree().process_frame
		if mode == "film":
			await _film()
		elif mode == "reel":
			await _reel()
		else:
			await _dump()
	get_tree().quit()


## The game's own pilots keep the game's own clips: converted once, before the libraries change.
func _warm_old() -> void:
	for m in job["models"]:
		if not m.get("old", false):
			continue
		var s := Set4Pilot.new()
		world.add_child(s)
		s.build(m["path"])
		for c in job["cases"]:
			for n in [c.get("clip", ""), c.get("up", "")]:
				if n != "":
					s.pack_clip(n, true, false)
					s.pack_clip(n, true, true)
		for n in ["smoke/Smoke_Rest", "smoke/Smoke_Drag", "hand/Hold_R", "hand/Sip_R_f", "hand/Sip_R_m"]:
			s.pack_clip(n, true, true)
		for n in ["Attention", "Salute"]:
			s.pack_clip("drill/" + n)
		s.free()


func _swap() -> void:
	Set4Pilot._let_go()
	for k in job.get("libs", {}):
		var p: PackedScene = load(job["libs"][k])
		p.take_over_path(UAL[k])
		keep.append(p)
	for n in job.get("dances", {}):
		DanceClip._clips[n] = JSON.parse_string(FileAccess.get_file_as_string(job["dances"][n]))


func _figure(m: Dictionary, c: Dictionary) -> Dictionary:
	Set4Pilot.FIT._roots.clear()  # (the game keeps the hairline it paints on the scalp by file name, and here its bob and ours have the same name)
	var holder := Node3D.new()
	world.add_child(holder)
	Set4Hold._holds = JSON.parse_string(FileAccess.get_file_as_string(m["holds"]))
	var f := {"m": m, "c": c, "node": holder, "t": 0.0, "log": [], "seat": 0.0}
	var s: Set4Pilot
	if c["kind"] == "drill":
		var ff := FuneralFigure.new(m["path"])
		holder.add_child(ff)
		s = ff.s4
		ff.set_pose(c["pose"], 0.0)
		s.ap.seek(0.0, true)
	else:
		holder.scale = Vector3.ONE * Set4Pilot.LOBBY_SCALE
		s = Set4Pilot.new()
		holder.add_child(s)
		s.build(m["path"])
	f["s"] = s
	if job["mode"] != "dump":
		s.set_skin(Chibi.SKIN_TONES[1])
		s.set_eyes(Color("#4f8fc0"))
	for p: AnimationPlayer in [s.ap, s.ap_up, s.ap_grip]:
		p.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	var sit := bool(c.get("sit", false))
	match c["kind"]:
		"state":
			s.drive(float(c.get("move", 0.0)), sit, bool(c.get("talk", false)))
			s.ap.play(s.ap.assigned_animation, 0.0)
			s.ap.seek(0.0, true)
		"clip":  # (IsoLife's, Set4Figure's)
			var n := s.pack_clip(c["clip"], bool(c.get("loop", true)))
			f["missing"] = n == ""
			if n != "":
				s.ap.play(n, 0.0)
				s.ap.seek(0.0, true)
			if c.get("cue", false):
				IsoCue.hold(s)
		"over":  # (an upper body clip over a state's)
			s.drive(0.0, sit)
			s.ap.play(s.ap.assigned_animation, 0.0)
			s.ap.seek(0.0, true)
			s.ap_up.play(s.pack_clip(c["up"], true, true), 0.0)
		"hold":
			s.drive(float(c.get("move", 0.0)), sit)
			s.ap.play(s.ap.assigned_animation, 0.0)
			s.ap.seek(0.0, true)
			s.set_smoke(c["thing"], "lit", Color.html("#d8c838"), c.get("item", ""))
			s.smoke.frozen = true
			s.ap_up.play(s.smoke._sip if c.get("go", false) else s.smoke._hold, 0.0)
		"salute":
			s.drive(0.0, false)
			var a := AwardsSalute.new()
			s._sk.add_child(a)
			a.on = true
			a.influence = 1.0
		"dance":
			s.dance = c["clip"]
			s.process_priority = 10
	if sit:
		f["seat"] = s.sit_hip() - SEAT_UNDER
	s._sk.skeleton_updated.connect(func():
		var o := PackedFloat32Array()
		for b in s._sk.get_bone_count():
			var x := s._sk.get_bone_global_pose(b)
			for r in 3:
				o.append_array([x.basis.x[r], x.basis.y[r], x.basis.z[r], x.origin[r]])
		f["now"] = o)
	return f


func _seconds(f: Dictionary) -> float:
	var c: Dictionary = f["c"]
	if c.has("seconds"):
		return float(c["seconds"])
	var s: Set4Pilot = f["s"]
	if c["kind"] == "dance":
		return DanceClip.length(c["clip"])
	if c.get("go", false):
		return s.ap_up.current_animation_length
	return s.ap.current_animation_length


func _tick(f: Dictionary, d: float) -> void:
	var s: Set4Pilot = f["s"]
	for p: AnimationPlayer in [s.ap, s.ap_up, s.ap_grip]:
		if p.is_playing():
			p.advance(d)
	f["t"] = float(f["t"]) + d


func _dump() -> void:
	var out := FileAccess.open(job["out"] + ".bin", FileAccess.WRITE)
	var index := []
	var at := 0
	for c in job["cases"]:
		figs = []
		for m in job["models"]:
			if c.has("only") and m["body"] not in c["only"]:
				continue
			figs.append(_figure(m, c))
		var secs := 0.0
		for f in figs:
			f["secs"] = _seconds(f)
			secs = maxf(secs, f["secs"])
		var n: int = maxi(1, int(round(secs / DT)))
		var step: int = maxi(1, int(ceil(float(n) / float(job.get("frames", 60)))))
		var got := []
		for f in figs:
			_tick(f, 0.0)
		for i in n:
			await get_tree().process_frame
			if i == 0:
				await get_tree().process_frame
			if i % step == 0:
				for f in figs:
					if f.has("now"):
						f["log"].append(f["now"])
				got.append(i * DT)
			for f in figs:
				_tick(f, DT)
		for f in figs:
			var s: Set4Pilot = f["s"]
			var bones := []
			for b in s._sk.get_bone_count():
				bones.append(s._sk.get_bone_name(b))
			for l in f["log"]:
				out.store_buffer((l as PackedFloat32Array).to_byte_array())
			index.append({"case": c["id"], "model": f["m"]["name"], "start": at, "frames": f["log"].size(), "times": got, "bones": bones, "seconds": f["secs"], "missing": f.get("missing", false),
				"scale": s._sk.global_basis.get_scale().x, "seat": f["seat"], "grip": _grip(s)})
			at += f["log"].size() * bones.size()  # (our pilots have more bones than the game's)
			(f["node"] as Node3D).free()
	out.close()
	FileAccess.open(job["out"] + ".json", FileAccess.WRITE).store_string(JSON.stringify(index))


func _grip(s: Set4Pilot) -> Array:  # (the prop's place on hand_r and her lips' gap, for the reach)
	if s.smoke == null:
		return []
	var g := s.smoke.grip_sk
	return [g.basis.x.x, g.basis.y.x, g.basis.z.x, g.origin.x, g.basis.x.y, g.basis.y.y, g.basis.z.y, g.origin.y, g.basis.x.z, g.basis.y.z, g.basis.z.z, g.origin.z]


# --- the film

func _studio_light(back: Color, ambient: Color, energy: float) -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = back
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = ambient
	env.ambient_light_energy = energy
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)


func _camera(size: float) -> void:
	get_viewport().msaa_3d = Viewport.MSAA_4X
	get_viewport().size = Vector2i(1920, 1080)
	var cam := Camera3D.new()
	cam.projection = Camera3D.PROJECTION_ORTHOGONAL
	cam.size = size
	add_child(cam)
	cam.look_at_from_position(Vector3(0, 0, 30), Vector3.ZERO)
	cam.current = true


func _studio() -> void:
	_studio_light(Color(0.36, 0.38, 0.41), Color(0.9, 0.92, 1.0), 0.75)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-42, 32, 0)
	add_child(sun)
	_camera(4.32)
	var ui := CanvasLayer.new()
	add_child(ui)
	title = _label(ui, Vector2(24, 8), 34)
	note = _label(ui, Vector2(24, 52), 20)
	for r in 2:
		for i in 4:
			var who: String = job["rows"][r][i]["name"]
			_label(ui, Vector2(24 + 480 * i, 90 + 490 * r), 19).text = who + ":  game's own | ours"


func _label(ui: Node, at: Vector2, px: int) -> Label:
	var l := Label.new()
	l.position = at
	l.add_theme_font_size_override("font_size", px)
	l.add_theme_color_override("font_outline_color", Color.BLACK)
	l.add_theme_constant_override("outline_size", 6)
	ui.add_child(l)
	return l


## Two rows (woman, man), four cells each (casual front, side, hardsuit front, side), in each cell the game's own pilot left of ours.
func _film() -> void:
	for c in job["cases"]:
		figs = []
		title.text = c["name"]
		note.text = c["use"]
		for r in 2:
			for i in 4:
				var cell: Dictionary = job["rows"][r][i]
				for k in 2:
					var key: String = ["old", "new"][k]
					var by_kind: Dictionary = cell.get("instead", {}).get(c["kind"], cell)
					var m: Dictionary = by_kind[key]
					if c.has("only") and m["body"] not in c["only"]:
						continue
					var f := _figure(m, c)
					var n: Node3D = f["node"]
					n.position = Vector3(-3.84 + 1.92 * i + 0.50 + 0.92 * k, 0.05 - 1.96 * r - 0.0, 0.0)
					n.rotation.y = (PI if c["kind"] != "x" else 0.0) + (0.0 if i % 2 == 0 else PI / 2.0)
					_ground(n, f)
					figs.append(f)
		var secs := 0.0
		for f in figs:
			secs = maxf(secs, _seconds(f))
		var loops := maxi(1, int(ceil(3.0 / secs)))
		var n: int = int(round(minf(secs * loops, 12.0) / DT))
		for f in figs:
			_tick(f, 0.0)
		for i in n:
			await get_tree().process_frame
			for f in figs:
				var s: Set4Pilot = f["s"]
				if not c.get("loop", true) and not s.ap.is_playing() and i % int(round(secs / DT)) == 0:
					s.ap.play(s.ap.assigned_animation, 0.0)
				if c.get("go", false) and not s.ap_up.is_playing():
					s.ap_up.play(s.smoke._sip, 0.0)
				_tick(f, DT)
		for f in figs:
			(f["node"] as Node3D).free()
	await get_tree().process_frame


## Four big figures beside each other, for showing: hers before and after, his before and after (`cells`), turned a little to the camera. Each case plays `hold` seconds, and may turn (`yaw`, `spin` in degrees) or come closer (`size`, `y`, `gap` in metres).
func _reel_studio() -> void:
	_studio_light(Color(0.80, 0.80, 0.80), Color(0.62, 0.62, 0.64), 0.9)
	for d in [[Vector3(-50, -30, 0), 1.0], [Vector3(-35, 160, 0), 0.45]]:
		var sun := DirectionalLight3D.new()
		sun.rotation_degrees = d[0]
		sun.light_energy = d[1]
		add_child(sun)
	_slab(self, Vector3(9.0, 0.008, 1.0), Vector3(0, -0.776, 0), Color(0.34, 0.35, 0.38))
	_camera(1.76)
	get_viewport().mesh_lod_threshold = 0.0
	for layer in get_tree().root.find_children("*", "CanvasLayer", true, false):
		(layer as CanvasLayer).visible = false


func _reel() -> void:
	for c in job["cases"]:
		figs = []
		var secs := 0.0
		var cells: Array = c.get("cells", job["cells"])
		var cam := get_viewport().get_camera_3d()
		cam.size = float(c.get("size", 1.76))
		cam.position.y = float(c.get("y", 0.0))
		for i in cells.size():
			var cell: Dictionary = cells[i]
			var m: Dictionary = cell["drill"] if c["kind"] == "drill" else cell["any"]
			var f := _figure(m, c)
			var n: Node3D = f["node"]
			n.position = Vector3((float(i) - (cells.size() - 1) * 0.5) * float(c.get("gap", 0.78)), -0.77 + float(c.get("rise", 0.0)), 0.0)
			n.rotation.y = PI + deg_to_rad(float(c.get("yaw", -28.0)))
			_ground(n, f)
			(n.get_node("floor") as Node3D).visible = false
			figs.append(f)
			secs = maxf(secs, _seconds(f))
		for f in figs:
			_tick(f, 0.0)
		for i in int(round(float(c.get("hold", 4.0)) / DT)):
			await get_tree().process_frame
			for f in figs:
				(f["node"] as Node3D).rotation.y = PI + deg_to_rad(float(c.get("yaw", -28.0)) + float(c.get("spin", 0.0)) * (i + 1) * DT)
				var s: Set4Pilot = f["s"]
				if c.get("go", false) and not s.ap_up.is_playing():
					s.ap_up.play(s.smoke._hold, 0.35)
				_tick(f, DT)
		for f in figs:
			(f["node"] as Node3D).free()
	await get_tree().process_frame


func _ground(n: Node3D, f: Dictionary) -> void:
	var k: float = Set4Pilot.LOBBY_SCALE / n.scale.x
	var floor_ := _slab(n, Vector3(0.62, 0.012, 0.62) * k, Vector3(0, -0.006, 0) * k, Color(0.24, 0.26, 0.29))
	if f["seat"] > 0.0:
		_slab(n, Vector3(0.40, f["seat"], 0.40), Vector3(0, f["seat"] * 0.5, 0.06), Color(0.30, 0.36, 0.33))
	floor_.name = "floor"


func _slab(n: Node3D, size: Vector3, at: Vector3, col: Color) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	var b := BoxMesh.new()
	b.size = size
	var m := StandardMaterial3D.new()
	m.albedo_color = col
	b.material = m
	mi.mesh = b
	mi.position = at
	n.add_child(mi)
	return mi
