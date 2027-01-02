// Made by sum117 for the mod Pilot Rework. It takes the place of the game's own shader of this name in Never Die in Vain, (c) 2026 Cigar-Frog Games, and uses its inputs. GNU General Public License, version 3 or later: LICENSE-CODE-GPL-3.0.txt.

// The talking face on the comms camera (the game's scripts/pilot_comms): drawn eyes, brows and mouths like the cels of an anime, picked and not blended, over the painted face of our models.
// The game hands over one picture, `original`, the one on the head's mesh. tools/comms_face.py puts the drawings and the seat into it. Without them (another mod's head) this shader has nothing to draw with.
shader_type spatial;
render_mode unshaded, depth_draw_always, cull_back;

uniform sampler2D original : source_color, filter_linear_mipmap;
uniform sampler2D sheet : source_color, filter_linear_mipmap, repeat_disable;   // (the game's own drawings, not used)
uniform float eyelid;       // open, half, closed, wide, narrow, happy
uniform float eyebrow;      // neutral, focused, worried, alarmed, smile
uniform float mouth;        // below 0: from the voice
uniform vec4 speech;        // jaw, spread, rounding, teeth
uniform vec2 expression;    // glad or sad, tense
uniform vec3 skin_gain = vec3(1.0);
uniform float male;
uniform float gaze;
uniform vec3 iris : source_color;
uniform sampler2D depth_tex : hint_depth_texture, filter_nearest, repeat_disable;
uniform sampler2D screen_tex : hint_screen_texture, filter_nearest, repeat_disable;

// Places of the drawings on the face (pilots/<body>/comms.json), in the pixels of its flat front view: 1024 for 26 cm, the height 1.69 m in the middle. The woman's first, then the man's.
//{faces}
//{comms}
const vec3 INK = vec3(0.012, 0.012, 0.03);
const float STEP = 0.008;   // metres between two surfaces that get a line between them
varying flat float window;  // 1 on the four points that cover the whole window
varying flat int who;
varying flat float eye_hidden;  // 1 under a hairstyle that hides an eye (tools/export_glb.py): no eye shows through that hair
varying flat vec3 skull;     // the middle of the head, for those four

void vertex() {
	who = int(male + 0.5);
	eye_hidden = 1.0 - COLOR.a;
	vec2 at = (UV * vec2(textureSize(original, 0)) - SEAT.xy) / SEAT.zw;
	window = float(all(greaterThan(at, vec2(0.0))) && all(lessThan(at, vec2(1.0))));
	if (window > 0.5) {
		skull = (MODELVIEW_MATRIX * vec4(VERTEX, 1.0)).xyz;
		POSITION = vec4(1.0 - step(0.5, at.x) * 2.0, 1.0 - step(0.5, at.y) * 2.0, 0.5, 1.0);
	} else {
		float jaw = clamp(speech.x * 1.2, 0.0, 1.0) * step(mouth, -0.5);   // the chin sinks a little with an open mouth
		float y = (who == 1 ? 1.611 : 1.595) - (UV2.y * 1024.0 - 512.0) / 2000.0;
		VERTEX.y -= 0.0045 * jaw * smoothstep(JAW_Y[who].x, JAW_Y[who].y, y);
		POSITION = PROJECTION_MATRIX * (MODELVIEW_MATRIX * vec4(VERTEX, 1.0));
	}
}

vec4 cel(vec2 p, vec2 origin, vec2 size, vec2 at, float i) {
	vec2 q = p - origin;
	float w = max(fwidth(p.x), 1.0);
	float inside = step(w, q.x) * step(w, q.y) * step(q.x, size.x - w) * step(q.y, size.y - w);
	vec2 full = vec2(textureSize(original, 0)) * 2.0;
	return textureGrad(original, (CELS.xy * 2.0 + at + vec2(i * size.x, 0.0) + clamp(q, vec2(0.0), size)) / full, dFdx(p) / full, dFdy(p) / full) * vec4(1.0, 1.0, 1.0, inside);
}

void over(inout vec3 c, vec4 a) {
	c = mix(c, a.rgb, a.a);
}

float far(vec2 uv, mat4 inv) {
	float d = textureLod(depth_tex, uv, 0.0).r;
	return d <= 0.0 ? 100.0 : -(inv * vec4(uv * 2.0 - 1.0, d, 1.0)).z / (inv * vec4(uv * 2.0 - 1.0, d, 1.0)).w;
}

bool bare(vec3 c) {
	return c.r > 0.03 && max(c.g, c.b) < c.r * 0.02;
}

// 1 where nothing but the seat lies behind. The face is not in the depth picture, so an oval stands for it.
float open(vec2 uv, mat4 inv, vec3 head) {
	vec4 ray = inv * vec4(uv * 2.0 - 1.0, 0.5, 1.0);
	vec2 off = (ray.xy / ray.z * head.z - head.xy + vec2(0.0, 0.03)) / vec2(0.088, 0.135);
	return step(50.0, far(uv, inv)) * step(1.0, dot(off, off));
}

// What the other meshes drew here. set4_skin hands bare skin over in pure red, because only the face is told the pilot's skin colour.
vec3 seen(vec2 uv, vec2 px) {
	vec3 c = textureLod(screen_tex, uv, 0.0).rgb;
	bool skin = bare(c);
	if (!skin && c.r > 2.0 * max(c.g, c.b)) {   // a pixel on its edge
		for (int i = 0; i < 4; i++) {
			skin = skin || bare(textureLod(screen_tex, uv + (i < 2 ? vec2(float(i * 2 - 1), 0.0) : vec2(0.0, float(i * 2 - 5))) * px, 0.0).rgb);
		}
	}
	return skin ? drawn(c.r / 0.47 * SKIN[who] / SKIN[who].r, 0.0) * skin_gain : c;
}

// A dark line where something lies clearly behind this point.
float line(vec2 uv, vec2 px, float own, mat4 inv) {
	float n = 0.0;
	n = max(n, far(uv + vec2(px.x, 0.0), inv) - own);
	n = max(n, far(uv - vec2(px.x, 0.0), inv) - own);
	n = max(n, far(uv + vec2(0.0, px.y), inv) - own);
	n = max(n, far(uv - vec2(0.0, px.y), inv) - own);
	return step(STEP, n);
}

// Which mouth: closed, half, open, shout, round, smile, smile_half, smile_open, clench
float lips() {
	bool glad = expression.x > 0.5, tense = expression.y > 0.5;
	if (mouth > -0.5) {
		return float[](glad ? 5.0 : 0.0, 1.0, 2.0, 8.0, 8.0, 4.0, 4.0, 8.0, 5.0, 0.0, 8.0, 3.0)[clamp(int(mouth + 0.5), 0, 11)];
	}
	float j = speech.x;
	if (j < 0.07) return glad ? 5.0 : 0.0;
	if (j < 0.38) return glad ? 6.0 : speech.z > 0.5 ? 4.0 : 1.0;
	return glad ? 7.0 : j > 0.94 && tense ? 3.0 : 2.0;
}

void fragment() {
	if (window > 0.5) {
		float own = far(SCREEN_UV, INV_PROJECTION_MATRIX);
		if (own > 50.0) {
			vec2 q = (SCREEN_UV - 0.5) * 0.885 + 0.5;
			ALBEDO = textureLod(original, (SEAT.xy + q * SEAT.zw) / vec2(textureSize(original, 0)), 0.0).rgb * 0.55;
			DEPTH = 0.00001;
		} else {
			vec2 px = vec2(VIEWPORT_SIZE.y / VIEWPORT_SIZE.x, 1.0) / 360.0;   // a pixel of the game's small window
			vec3 c = seen(SCREEN_UV, 1.0 / VIEWPORT_SIZE);
			c = lit(c, max(open(SCREEN_UV + vec2(4.6, -1.6) * px, INV_PROJECTION_MATRIX, skull), 0.55 * open(SCREEN_UV + vec2(-3.0, -1.0) * px, INV_PROJECTION_MATRIX, skull)));
			ALBEDO = mix(c, INK, line(SCREEN_UV, 1.0 / VIEWPORT_SIZE, own, INV_PROJECTION_MATRIX));
			DEPTH = textureLod(depth_tex, SCREEN_UV, 0.0).r * 1.003;   // (2 mm nearer, so that all four samples of a pixel take it)
		}
	} else {
		vec3 c = texture(original, UV).rgb;
		vec2 v = (UV2 * 1024.0 - 512.0) / 2000.0;
		vec2 p = vec2(v.x, 1.69 - (who == 1 ? 1.611 : 1.595) + v.y) / 0.26 * 1024.0 + 512.0;
		int ei = int[](0, 1, 2, 5, 3, 6)[clamp(int(eyelid + 0.5), 0, 5)];
		ei = ei == 1 && expression.x < -0.6 ? 4 : ei;   // (the game's half closed eye is also its worried one)
		float eye = float(ei), brow = clamp(round(eyebrow), 0.0, 4.0);
		for (int i = 0; i < 3; i++) {
			vec4 b = CLEAN[who * 3 + i];
			c = mix(c, SKIN[who], step(b.x, p.x) * step(p.x, b.z) * step(b.y, p.y) * step(p.y, b.w));
		}
		float side = p.x < MIDDLE_X[who] ? 1.0 : -1.0;
		vec2 e = vec2(side > 0.0 ? p.x : 2.0 * MIDDLE_X[who] - p.x, p.y);
		vec4 white = cel(e, EYE_FROM[who], vec2(288.0, 232.0), vec2(0.0, 232.0), eye);
		vec3 ball = white.rgb;
		vec2 o = (e - IRIS_AT[who] - vec2(round(gaze / 3.0) * 5.0 * side, IRIS_SHIFT[who * 7 + ei])) / IRIS_SIZE[who * 7 + ei];
		vec4 ring = cel(o, vec2(-56.0), vec2(112.0), vec2(1640.0, 600.0), 0.0);
		ring.rgb = mix(ring.rgb, iris * ring.rgb / IRIS[who], step(0.02, max(ring.r, max(ring.g, ring.b)) - 0.012));
		over(ball, ring);
		over(ball, cel(vec2(o.x * side, o.y), vec2(-56.0), vec2(112.0), vec2(1752.0, 600.0), 0.0));
		c = mix(c * skin_gain, ball, white.a);
		vec4 lid = cel(e, EYE_FROM[who], vec2(288.0, 232.0), vec2(0.0), eye);
		vec4 hairs = cel(e, BROW_FROM[who], vec2(300.0, 136.0), vec2(0.0, 464.0), brow);
		over(c, lid);
		over(c, hairs);
		over(c, cel(p, MOUTH_FROM[who], vec2(164.0, 144.0), vec2(0.0, 600.0), lips()));
		float ink = max(hairs.a, max(lid.a, white.a));

		// The hair's hard shadow: is there hair a little above and to the left, close in front?
		float own = -VERTEX.z, hit = 0.0;
		vec2 to = vec2(-0.0165, -0.042) * (0.72 / own) / vec2(1.3333, 1.0);
		for (int i = 0; i < 4; i++) {
			vec2 j = (vec2(float(i & 1), float(i >> 1)) - 0.5) / VIEWPORT_SIZE;
			float d = own - far(SCREEN_UV + to + j, INV_PROJECTION_MATRIX);
			hit += step(0.003, d) * step(d, 0.09);
		}
		if (eye_hidden < 0.5 && p.y > CHEEKS_Y[who] && abs(p.x - MIDDLE_X[who]) < 250.0) hit = 0.0;   // no crumbs of a hair tip on the cheeks
		vec3 n = normalize(NORMAL);
		float light = (1.0 - hit * 0.25) * smoothstep(-0.14, -0.10, dot(n, KEY));
		float rim = smoothstep(0.76, 0.79, 1.0 - max(0.0, dot(n, VIEW))) * step(0.25, n.x) * 0.8 * step(RIM_Y[who].x, p.y) * step(p.y, RIM_Y[who].y);
		ALBEDO = lit(drawn(c, mix(light, 1.0, ink * 0.35)), rim);

		// What hangs close in front of the face, hair above all: seen again, because the blue edge of the window's sheet would run along it. Brows and eyes show through it a little.
		float here = far(SCREEN_UV, INV_PROJECTION_MATRIX);
		bool over_it = own - here > 0.002 && own - here < 0.055;
		if (over_it) {
			ALBEDO = mix(mix(seen(SCREEN_UV, 1.0 / VIEWPORT_SIZE), INK, line(SCREEN_UV, 1.0 / VIEWPORT_SIZE, here, INV_PROJECTION_MATRIX)), drawn(hairs.a > lid.a ? hairs.rgb : lid.a > 0.5 ? lid.rgb : ball, 1.0), 0.55 * ink * (1.0 - eye_hidden));
		}
		vec4 near = PROJECTION_MATRIX * vec4(VERTEX + VIEW * 0.06, 1.0);
		DEPTH = own - here < 0.055 ? near.z / near.w : FRAGCOORD.z;   // (always before the sheet, which is 2 mm nearer than what it shows: a collar just behind the chin would cover the chin)
	}
}
