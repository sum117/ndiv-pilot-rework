// Never Die in Vain, (c) 2026 Cigar-Frog Games. GNU General Public License, version 3 or later: LICENSE-CODE-GPL-3.0.txt.
// Changed on 2026-12-31 by sum117 for the mod Pilot Rework: a cel light() for the reworked pilots, and what fragment() hands to it.

// A set 4 pilot's body with its skin re-toned (2026-11-02, the Developer: skin colour choice on the Meshy pilots).
// Meshy paints the skin one flat peach, apart from everything else on the body, so the texels that read as that peach
// (in sRGB: red over green over blue, warm but not orange, not dark) are moved from the sheet's skin colour to the
// chosen one by a ratio, which keeps the texture's own shading. Set4Pilot swaps this in for each body surface.
shader_type spatial;

uniform sampler2D albedo_tex : source_color, filter_linear_mipmap, repeat_disable;
uniform sampler2D normal_tex : hint_normal, filter_linear_mipmap, repeat_disable;
uniform sampler2D orm_tex : hint_default_white, filter_linear_mipmap, repeat_disable;  // (glTF: roughness G, metallic B)
uniform bool has_normal = false;
uniform bool has_orm = false;
uniform float roughness = 1.0;
uniform float metallic = 0.0;
uniform vec3 sheet_skin : source_color = vec3(0.98, 0.77, 0.63);  // the peach Meshy draws
uniform vec3 skin : source_color = vec3(0.98, 0.77, 0.63);        // the one chosen
// The irises (tools/blender/pilot_iris_mask.py: a mask per body over its texture) take the chosen eye colour, scaled by
// how bright each texel of the sheet's amber was (the pupil stays dark, the catchlight bright).
uniform sampler2D iris_mask : hint_default_black, filter_nearest, repeat_disable;  // (nearest: its lone texels, smoothed, came out half amber)
uniform bool has_iris = false;
uniform vec3 sheet_iris : source_color = vec3(0.86, 0.52, 0.14);
uniform vec3 eyes : source_color = vec3(0.86, 0.52, 0.14);

float skin_weight(vec3 s) {  // s in sRGB
	float rb = s.r - s.b;
	float w = smoothstep(0.50, 0.58, s.r);
	w *= step(s.g, s.r) * step(s.b, s.g);
	w *= smoothstep(0.08, 0.14, rb) * (1.0 - smoothstep(0.43, 0.50, rb));
	w *= smoothstep(0.26, 0.32, min(s.r, min(s.g, s.b)));
	return w;
}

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
	vec3 s = pow(c, vec3(1.0 / 2.2));
	vec3 ratio = skin / max(sheet_skin, vec3(0.01));
	ALBEDO = mix(c, c * ratio, skin_weight(s));
	if (has_iris) {
		float lum = dot(c, vec3(0.2126, 0.7152, 0.0722)) / max(dot(sheet_iris, vec3(0.2126, 0.7152, 0.0722)), 0.01);
		ALBEDO = mix(ALBEDO, eyes * lum, texture(iris_mask, UV).r);
	}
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
	soft = mix(0.03, 0.05, skin_weight(s));
	edge = mix(0.08, -0.12, skin_weight(s));
	if (cel > 0.5) {
		ROUGHNESS = texture(orm_tex, UV).g;   // (the material's own factor is only for Godot's toon light)
		NORMAL = normalize(mix(NORMAL, VIEW, 0.7));   // the light of the sky lies evenly on it, so that no soft gradient models the cheeks
	}
	if (comms > 0.5) {
		float hi = max(c.r, max(c.g, c.b));
		float lamp = smoothstep(0.30, 0.45, hi) * smoothstep(0.55, 0.72, (hi - min(c.r, min(c.g, c.b))) / max(hi, 0.01)) * step(c.r, c.b);
		if (skin_weight(s) > 0.5) {
			EMISSION = vec3(c.r * 0.47, 0.0, 0.0);   // bare skin inside the collar and under the hair: always in the shade, and in the pilot's colour by pilot_comms_face
		} else {
			EMISSION = mix(drawn(c, smoothstep(0.03, 0.07, dot(normalize(form), KEY))), c * vec3(1.05, 1.25, 1.4), lamp);
		}
		ALBEDO = vec3(0.0);   // (no lamp of the game adds anything)
		ROUGHNESS = 1.0;
		METALLIC = 0.0;
		cel = 1.0;
		SPECULAR = 0.0;
	}
}
