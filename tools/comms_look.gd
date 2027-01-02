#--- look.gd
extends SceneTree
## Films pilots with the game's own feed.gd, face.gd and speech.gd. Written and started by tools/comms_look.py.


func _initialize() -> void:
	go()


func go() -> void:
	var todo: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://jobs.json"))
	if not ProjectSettings.load_resource_pack(todo.mod):
		push_error("cannot load " + todo.mod)
	var kept := []  # (a shader that nobody holds would be read from the zip again)
	for n in todo.shaders:
		var sh: Shader = load("res://shaders/%s.gdshader" % n)
		sh.code = todo.shaders[n]
		kept.append(sh)
	var feed: SubViewport = load("res://scripts/pilot_comms/feed.gd").new()
	root.add_child(feed)
	feed.setup(Vector2i(Vector2(480, 360) * todo.scale))
	feed.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	var atlas = load("res://scripts/pilot_comms/atlas.gd")
	atlas.draw()
	for j in todo.jobs:
		var face = load("res://scripts/pilot_comms/face.gd").new()
		var male := int(String(j.model).contains("mhs_") or String(j.model).contains("/male_"))
		var look := {"body": "male" if male else "female", "skin": int(j.get("skin", 1)), "eyes": j.get("eyes", "#ba7130"), "tint": j.get("hair", "")}
		var ok: bool = face.prepare(male, look, load("res://assets/pilots/set4/%s.glb" % j.model))
		print("FACE ", j.model, " ", ok)
		if not ok:
			continue
		face.finish(look)
		feed.use(face)
		var voice = load("res://scripts/pilot_comms/speech.gd").new()
		var wav := AudioStreamWAV.load_from_file(j.line) if j.line != "" else null
		var blink := 1.3
		var at: Array = j.at
		var last: float = (wav.get_length() + 0.4 if wav else 4.0) if j.film else at.max()
		var k := 0
		for i in int(last * todo.fps) + 1:
			var t: float = i / todo.fps
			if t >= blink:
				feed.blink_at = t
				blink = t + 3.43 + 0.6 * sin(t)
			var a := absf(sin(t * 9.0)) * (0.65 + 0.35 * sin(t * 3.7))
			var said := Vector4(0.45 * a, 0.3, 0.2 + 0.2 * sin(t * 5.3), 0.0)
			if wav:
				said = voice.sample(wav, t) if t < wav.get_length() else Vector4.ZERO
			feed.animate(t, int(j.mood), -1, said)
			await process_frame
			var wanted: bool = j.film or at.any(func(a): return int(round(a * todo.fps)) == i)
			if wanted:
				await RenderingServer.frame_post_draw
				feed.get_texture().get_image().save_png("%s_%04d.png" % [j.out, k])
				k += 1
	quit()
#--- chibi.gd
class_name Chibi
const SKIN_TONES := [Color("#ffe1cc"), Color("#f2c49e"), Color("#c98f62"), Color("#8a5a3c")]


static func _col(v: Variant, fallback: Color) -> Color:
	return v if v is Color else Color.html(v) if v is String and Color.html_is_valid(v) else fallback
#--- set4_pilot.gd
class_name Set4Pilot
extends Node
static var _hair_lum := {}
var model: Node3D


static func hair_tint_of(look: Dictionary) -> String:
	return look.get("tint", "")


func set_hair_tint(col: Color) -> void:
	for mi: MeshInstance3D in model.find_children("hair*", "MeshInstance3D", true, false):
		var bm := mi.get_active_material(0) as BaseMaterial3D
		var sm := ShaderMaterial.new()
		sm.shader = load("res://shaders/set4_hair_tint.gdshader")
		sm.set_shader_parameter("albedo_tex", bm.albedo_texture)
		sm.set_shader_parameter("has_normal", true)
		sm.set_shader_parameter("normal_tex", bm.normal_texture)
		sm.set_shader_parameter("has_orm", true)
		sm.set_shader_parameter("orm_tex", bm.roughness_texture)
		sm.set_shader_parameter("roughness", bm.roughness)
		sm.set_shader_parameter("metallic", bm.metallic)
		sm.set_shader_parameter("hair", col)
		sm.set_shader_parameter("base_lum", _hair_lum.get(bm.albedo_texture.resource_path, 0.1))
		mi.set_surface_override_material(0, sm)
