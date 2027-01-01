@tool
extends EditorScenePostImport
## Import script of the jackets (pack_mod.py). A jacket is worn by skeletons that are not ours too: the game's dog and frog
## have no helper bones, and Godot ties a bind without a bone to bone 0, which pulls the cloth to the floor. Each helper lies
## on a real bone and never moves against it, so its bind goes to that bone. The shear stays in the bind matrix.


func _post_import(scene: Node) -> Object:
	var helper := RegEx.create_from_string("^(?:(pelvis)|(\\w+))_(?:elbow|knee|hip)(_[lr])$")
	var skins := {}
	for m: MeshInstance3D in scene.find_children("*", "MeshInstance3D", true, false):
		if m.skin != null:
			skins[m.skin] = true
	for skin: Skin in skins:
		for i in skin.get_bind_count():
			var hit := helper.search(skin.get_bind_name(i))
			if hit:
				skin.set_bind_name(i, hit.get_string(1) if hit.get_string(1) else hit.get_string(2) + hit.get_string(3))
	return scene
