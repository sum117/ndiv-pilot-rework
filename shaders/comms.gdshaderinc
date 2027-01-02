// The comms camera (SETTINGS > AESTHETICS > PILOT COMMS, the game's scripts/pilot_comms/feed.gd): pilots on it look drawn, in two flat tones with a hard blue rim. pack_mod.py puts this text where a shader says //{comms}.
// Everywhere else nothing changes. The camera is known by its place and its lens, which no other camera in the game has.
bool on_comms(mat4 camera, mat4 lens) {
	vec3 at = camera[3].xyz;
	return abs(at.x) < 0.0005 && abs(at.y - 1.603) < 0.012 && abs(at.z - 0.862) < 0.002 && camera[2].z > 0.99999 && abs(abs(lens[1][1]) - 4.1653) < 0.01;
}

const vec3 KEY = vec3(-0.4206, 0.5508, 0.7210);   // from the upper left of the picture

vec3 drawn(vec3 c, float light) {
	return c * mix(vec3(0.47, 0.44, 0.66), vec3(0.90, 0.88, 0.97), light);
}

vec3 lit(vec3 c, float rim) {
	return mix(c, vec3(0.30, 0.62, 1.0) * (0.55 + 0.9 * dot(c, vec3(0.333))), rim);
}
