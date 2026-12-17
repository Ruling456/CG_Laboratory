#version 450
layout(location = 0) in vec3 inPosition;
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
void main() { gl_Position = ubo.lightViewProjection * ubo.model * vec4(inPosition, 1.0); }
