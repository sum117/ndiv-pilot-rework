extends SceneTree
# The finished GLBs under the game's own lights, drawn with the mod's shaders. Run by celview.py, which writes jobs.json:
# {"out":png,"size":[w,h],"light":"room|studio|wardrobe","cel":true,"parts":[glb,...],"clip":"","at":0,"eye":[yaw,pitch],"look":[x,y,z],"span":m,"tint":"","skin":""}
func light(root: Node, kind: String) -> void:
	var we := WorldEnvironment.new(); var env := Environment.new(); we.environment = env; root.add_child(we)
	env.background_mode = Environment.BG_COLOR; env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	if kind == "studio":   # clothing_studio.gd
		env.background_color = Color(.8, .8, .8); env.ambient_light_color = Color(.62, .62, .64); env.ambient_light_energy = .9
		for d in [[Vector3(-50, -30, 0), 1.0, Color.WHITE, true], [Vector3(-35, 160, 0), .45, Color.WHITE, false]]:
			var s := DirectionalLight3D.new(); s.rotation_degrees = d[0]; s.light_energy = d[1]; s.light_color = d[2]; s.shadow_enabled = d[3]; root.add_child(s)
		return
	if kind == "wardrobe":   # the preview in wardrobe.gd
		env.background_color = Color(.08, .1, .14); env.ambient_light_color = Color(.75, .78, .85); env.ambient_light_energy = .6
		var w := DirectionalLight3D.new(); w.rotation_degrees = Vector3(-40, 30, 0); w.light_energy = 1.1; root.add_child(w)
		return
	env.background_color = Color(.23, .2, .18); env.ambient_light_color = Color(1, .93, .84); env.ambient_light_energy = .42   # chibi_lobby.gd; the pilot faces the camera, which stands at yaw 45 in the room
	var sun := DirectionalLight3D.new(); sun.light_color = Color(1, .88, .7); sun.light_energy = .6; sun.rotation_degrees = Vector3(-38, 70 - 45, 0); sun.shadow_enabled = true; root.add_child(sun)
	for p in [Vector3(-1.2, 2.7, 1.0), Vector3(1.6, 2.7, 1.2)]:
		var o := OmniLight3D.new(); o.light_color = Color(1, .86, .66); o.omni_range = 6.5; o.omni_attenuation = .8; o.light_energy = LAMP_E * .7; o.position = p; root.add_child(o)
const LAMP_E := 1.1
func dress(n: Node, j: Dictionary) -> void:
	for m: MeshInstance3D in n.find_children("*", "MeshInstance3D", true, false):
		var hair := String(m.name).begins_with("hair")
		for s in m.mesh.get_surface_count():
			var b := m.get_active_material(s) as BaseMaterial3D
			if b == null or not j.cel: continue
			var x := ShaderMaterial.new(); x.shader = load("res://shaders/%s.gdshader" % ("set4_hair_tint" if hair else "set4_skin"))
			x.set_shader_parameter("albedo_tex", b.albedo_texture); x.set_shader_parameter("has_normal", b.normal_enabled and b.normal_texture != null); x.set_shader_parameter("normal_tex", b.normal_texture)
			x.set_shader_parameter("has_orm", b.roughness_texture != null); x.set_shader_parameter("orm_tex", b.roughness_texture); x.set_shader_parameter("roughness", b.roughness); x.set_shader_parameter("metallic", b.metallic)
			if j.get("skin", "") != "": x.set_shader_parameter("sheet_skin", Color(.98, .77, .63)); x.set_shader_parameter("skin", Color(j.skin))
			if hair:
				if j.get("tint", "") == "":
					if j.get("toon", true): b.diffuse_mode = BaseMaterial3D.DIFFUSE_TOON; b.roughness = .08; b.specular_mode = BaseMaterial3D.SPECULAR_DISABLED; b.metallic_specular = 0.0
					continue
				x.set_shader_parameter("hair", Color(j.tint)); x.set_shader_parameter("base_lum", .1)
			m.set_surface_override_material(s, x)
func _initialize() -> void: go()
func go() -> void:
	for j in JSON.parse_string(FileAccess.get_file_as_string("res://jobs.json")):
		var v := SubViewport.new(); v.size = Vector2i(j.size[0], j.size[1]); v.own_world_3d = true; v.msaa_3d = Viewport.MSAA_4X; v.render_target_update_mode = SubViewport.UPDATE_ALWAYS; root.add_child(v)
		light(v, j.light)
		for f in j.parts:
			var d := GLTFDocument.new(); var st := GLTFState.new(); var e := d.append_from_file(f, st)
			if e != OK: push_error("cannot read " + f); continue
			var n := d.generate_scene(st); v.add_child(n); dress(n, j)
			for a: AnimationPlayer in n.find_children("*", "AnimationPlayer", true, false):
				if j.get("clip", "") != "" and a.has_animation(j.clip): a.play(j.clip); a.seek(j.at, true); a.pause()
		var c := Camera3D.new(); c.projection = Camera3D.PROJECTION_ORTHOGONAL; c.size = j.span; c.near = .01; v.add_child(c)
		var q := Basis(Vector3.UP, deg_to_rad(j.eye[0])) * Basis(Vector3.RIGHT, deg_to_rad(-j.eye[1])); c.transform = Transform3D(q, Vector3(j.look[0], j.look[1], j.look[2]) + q * Vector3(0, 0, 4)); c.current = true
		for i in 3: await process_frame
		await RenderingServer.frame_post_draw
		v.get_texture().get_image().save_png(j.out); v.queue_free()
	print("drawn"); quit()
