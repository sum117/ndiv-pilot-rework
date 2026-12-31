// The cel look of the reworked pilots, for the bodies, the hair and the jackets. pack_mod.py puts this text where a shader says //{toon}.
// Every other model that uses the same shader keeps the game's own light: only a texture marked by export_glb.py (occlusion red = 0.5) turns `cel` on.
varying vec3 form;    // the model's own normal: it draws the border between light and shade
varying float cel;    // 1 on the reworked pilots
varying float soft;   // half the width of that border
varying float edge;   // where it runs: below 0 the light reaches round the form, which keeps a face mostly lit

// Every pow() here needs a base that is never below 0, not even by a rounding error: one broken pixel becomes a black patch as soon as the glow of a room spreads it.
float burley_ggx(float ndl, float ndv, float ndh, float ldh, float rough, out float spec) {
	float f = 2.0 * ldh * ldh * rough - 0.5;
	float a = rough * rough;
	float a2 = a * a;
	float d = ndh * ndh * (a2 - 1.0) + 1.0;
	spec = ndl * a2 / (PI * d * d) * 0.5 / max(mix(2.0 * ndl * ndv, ndl + ndv, a), 0.0001);
	return ndl * (1.0 + f * pow(1.0 - ndv, 5.0)) * (1.0 + f * pow(1.0 - ndl, 5.0)) / PI;
}

void light() {
	if (cel < 0.5) {
		vec3 h = normalize(VIEW + LIGHT + 0.00001);
		float ldh = clamp(dot(LIGHT, h), 0.0, 1.0);
		float spec;
		DIFFUSE_LIGHT += LIGHT_COLOR * ATTENUATION * (1.0 - METALLIC) * burley_ggx(clamp(dot(NORMAL, LIGHT), 0.0, 1.0), clamp(dot(NORMAL, VIEW), 0.0001, 1.0), clamp(dot(NORMAL, h), 0.0, 1.0), ldh, max(ROUGHNESS, 0.03), spec);
		vec3 f0 = mix(vec3(0.04), ALBEDO, METALLIC);
		SPECULAR_LIGHT += LIGHT_COLOR * ATTENUATION * SPECULAR_AMOUNT * spec * (f0 + (1.0 - f0) * pow(1.0 - ldh, 5.0));
	} else {
		float reach = LIGHT_IS_DIRECTIONAL ? smoothstep(0.25, 0.75, ATTENUATION) : ATTENUATION;
		float lit = smoothstep(-soft, soft, dot(form, LIGHT) - edge);
		vec3 one = LIGHT_COLOR * reach * mix(0.30, 0.86, lit) / PI;
		one *= min(1.0, 0.66 / max(max(one.r, max(one.g, one.b)), 0.0001));   // a strong lamp beside a strong ambient light (the wardrobe's preview) turns no pale skin white
		DIFFUSE_LIGHT = mix(DIFFUSE_LIGHT + one, max(DIFFUSE_LIGHT, one), 0.6);   // where two lights overlap the second adds little: no burnt patches
		if (ROUGHNESS < 0.5) {   // lamps, buttons, armour: one hard spot
			float s = pow(max(dot(form, normalize(LIGHT + VIEW + 0.00001)), 0.0), 60.0);
			SPECULAR_LIGHT += LIGHT_COLOR * reach * smoothstep(0.45, 0.55, s) * 0.12;
		}
	}
}
