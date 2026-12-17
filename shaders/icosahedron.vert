#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 2) out vec2 uv;
layout(location = 3) out vec4 shadowPosition;
layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 worldNormal;

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 mvp;
    mat4 model;
    mat4 lightViewProjection;
    vec4 lightDirection;
    vec4 lightColorIntensity;
    vec4 ambientMaterial;
    vec4 diffuseMaterial;
    vec4 specularShininess;
    vec4 cameraPosition;
} ubo;

void main() {
    uv = inUV;
    gl_Position = ubo.mvp * vec4(inPosition, 1.0);
    worldPosition = (ubo.model * vec4(inPosition, 1.0)).xyz;
    shadowPosition = ubo.lightViewProjection * vec4(worldPosition, 1.0);
    worldNormal = normalize(mat3(ubo.model) * inNormal);
}
