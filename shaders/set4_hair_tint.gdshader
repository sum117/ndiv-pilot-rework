// Never Die in Vain, (c) 2026 Cigar-Frog Games. GNU General Public License, version 3 or later: LICENSE-CODE-GPL-3.0.txt.
// Changed on 2026-12-31 by sum117 for the mod Pilot Rework: a cel light() for the reworked pilots, and what fragment() hands to it.

// A set 4 pilot's hair in a colour of its own (2026-11-02, the Developer: "check the best girls have correct hair
// styles and coloration": Zero wing's crimson, silver-white and black on the stock styles). Each texel's brightness,
// over the hair texture's mean (base_lum), sets how bright the chosen colour is there: the strands' light and shade
// kept, the hue the look's. `contrast` < 1 eases it, so a dark style lifted to silver doesn't blow out.
shader_type spatial;

uniform sampler2D albedo_tex : source_color, filter_linear_mipmap, repeat_disable;
uniform sampler2D normal_tex : hint_normal, filter_linear_mipmap, repeat_disable;
uniform sampler2D orm_tex : hint_default_white, filter_linear_mipmap, repeat_disable;  // (glTF: roughness G, metallic B)
uniform bool has_normal = false;
uniform bool has_orm = false;
uniform float roughness = 1.0;
uniform float metallic = 0.0;
uniform vec3 hair : source_color = vec3(0.23, 0.16, 0.13);
uniform float base_lum = 0.05;
uniform float contrast = 0.7;

//{comms}
//{toon}
varying flat float comms;

void vertex() {
	comms = float(on_comms(INV_VIEW_MATRIX, PROJECTION_MATRIX));
#ifdef COMMS_PASS   // pack_mod.py makes a second shader of this one, for models that keep their material: nothing of it is there on any other camera
	VERTEX += normalize(INV_VIEW_MATRIX[3].xyz - VERTEX) * 0.0004;
	POSITION = comms > 0.5 ? PROJECTION_MATRIX * (MODELVIEW_MATRIX * vec4(VERTEX, 1.0)) : vec4(0.0, 0.0, 0.0, 1.0);
#endif
}

void fragment() {
	vec3 c = texture(albedo_tex, UV).rgb;
	float k = dot(c, vec3(0.2126, 0.7152, 0.0722)) / max(base_lum, 0.002);
	// Very bright flecks in the dark styles are bits of the source scalp baked into the strands.
	if (base_lum < 0.075 && k > 5.0) {
		k = 0.85;
	}
	ALBEDO = min(hair * pow(k, contrast), vec3(1.0));
#ifdef COMMS_PASS
	ALBEDO = c;
#endif
	if (has_normal) {
		NORMAL_MAP = texture(normal_tex, UV).rgb;
	}
	if (has_orm) {
		vec4 orm = texture(orm_tex, UV);
		ROUGHNESS = orm.g * roughness;
		METALLIC = orm.b * metallic;
	} else {
		ROUGHNESS = roughness;
		METALLIC = metallic;
	}
	form = NORMAL;
	cel = has_orm && abs(texture(orm_tex, UV).r - 0.5) < 0.03 ? 1.0 : 0.0;
	soft = 0.05;
	edge = 0.0;
	if (cel > 0.5) {
		ROUGHNESS = texture(orm_tex, UV).g;   // (the material's own factor is only for Godot's toon light)
		NORMAL = normalize(mix(NORMAL, VIEW, 0.7));   // the light of the sky lies evenly on it, so that no soft gradient models the cheeks
	}
	if (comms > 0.5) {
		ALBEDO = max(ALBEDO, ALBEDO.r * 0.04);   // (pure red means bare skin to pilot_comms_face)
		EMISSION = drawn(ALBEDO, smoothstep(-0.02, 0.02, dot(normalize(form), KEY)));
		ALBEDO = vec3(0.0);   // (no lamp of the game adds anything)
		ROUGHNESS = 1.0;
		METALLIC = 0.0;
		cel = 1.0;
		SPECULAR = 0.0;
	}
}
