#version 450

layout(location = 2) in vec2 uv;
layout(location = 3) in vec4 shadowPosition;
layout(set = 0, binding = 2) uniform sampler2DShadow shadowMap;
layout(set = 0, binding = 1) uniform sampler2D albedoTexture;
layout(location = 0) out vec4 outColor;
layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;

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
    vec3 n = normalize(worldNormal);
    vec3 l = normalize(-ubo.lightDirection.xyz);
    vec3 v = normalize(ubo.cameraPosition.xyz - worldPosition);
    float ndotl = max(dot(n, l), 0.0);
    vec3 albedo = texture(albedoTexture, uv).rgb;
    vec3 ambient = ubo.ambientMaterial.rgb * albedo;
    vec3 diffuse = ubo.lightColorIntensity.rgb * albedo * ndotl * ubo.lightColorIntensity.a;
    vec3 h = normalize(l + v);
    float highlight = ndotl > 0.0 ? pow(max(dot(n, h), 0.0), ubo.specularShininess.a) : 0.0;
    vec3 specular = ubo.lightColorIntensity.rgb * ubo.specularShininess.rgb * highlight * ubo.lightColorIntensity.a;
    vec3 shadowCoord = shadowPosition.xyz / shadowPosition.w;
    shadowCoord.xy = shadowCoord.xy * 0.5 + 0.5;
    float visibility = 1.0;
    if (shadowCoord.z >= 0.0 && shadowCoord.z <= 1.0)
        visibility = texture(shadowMap, shadowCoord);
    outColor = vec4(ambient + visibility * (diffuse + specular), 1.0);
}
