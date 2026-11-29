import { describe, expect, it } from 'vitest'
import { BufferGeometry, InstancedMesh, Mesh, type Material } from 'three'
import { createFishGeometry, createFishMesh, FISH_POSE_TEXELS } from '../../src/tanks/fish'
import { FishSchool } from '../../src/tanks/simulation'
import { createDocks } from '../../src/tanks/docks'

describe('Procedural Tanks geometry', () => {
  it('builds a complete fish with finite positions, normals, colors, and forked tail extent', () => {
    const geometry = createFishGeometry()
    const position = geometry.getAttribute('position')
    const index = geometry.getIndex()!
    expect(index.count).toBeGreaterThan(2000)
    expect(position.count).toBeLessThan(index.count / 4)
    expect(Array.from(index.array).every(vertex => vertex < position.count)).toBe(true)
    for (const name of ['position', 'normal', 'color']) {
      const attribute = geometry.getAttribute(name)
      expect(attribute.count).toBe(position.count)
      expect(Array.from(attribute.array).every(Number.isFinite)).toBe(true)
    }
    const fins = geometry.getAttribute('finRole')
    expect(fins.count).toBe(position.count)
    expect(Array.from(fins.array).filter(value => value === 1)).toHaveLength(6)
    expect(Array.from(fins.array).filter(value => value === -1)).toHaveLength(6)
    geometry.computeBoundingBox()
    expect(geometry.boundingBox!.min.x).toBeLessThan(-0.7)
    expect(geometry.boundingBox!.max.x).toBeGreaterThan(0.48)
    expect(geometry.boundingBox!.max.y).toBeGreaterThan(0.17)
    geometry.dispose()
  })

  it('joins the thickened tail to the body and welds both sides along the fork', () => {
    const geometry = createFishGeometry()
    const points = geometry.getAttribute('position')
    const faces = geometry.getIndex()!.array
    const tailEdges = new Map<string, number>()
    let crossesRoot = false
    for (let i = 0; i < faces.length; i += 3) {
      const corners = [faces[i], faces[i + 1], faces[i + 2]]
      const xs = corners.map(vertex => points.getX(vertex))
      crossesRoot ||= Math.min(...xs) < -0.46 && Math.max(...xs) > -0.451
      for (let j = 0; j < 3; j++) {
        const a = corners[j], b = corners[(j + 1) % 3]
        if (points.getX(a) > -0.449 || points.getX(b) > -0.449) continue
        const edge = `${Math.min(a, b)}:${Math.max(a, b)}`
        tailEdges.set(edge, (tailEdges.get(edge) ?? 0) + 1)
      }
    }
    const tail = Array.from({ length: points.count }, (_, i) => i).filter(i => points.getX(i) < -0.46)
    expect(crossesRoot).toBe(true)
    expect(tailEdges.size).toBeGreaterThan(0)
    expect([...tailEdges.values()].every(count => count === 2)).toBe(true)
    expect(Math.max(...tail.map(i => Math.abs(points.getZ(i))))).toBeGreaterThan(0.01)
    for (const [x, y] of [[-0.72, 0.15], [-0.72, -0.14], [-0.62, 0]]) {
      expect(tail.some(i => Math.abs(points.getX(i) - x) < 0.00001 && Math.abs(points.getY(i) - y) < 0.00001
        && points.getZ(i) === 0)).toBe(true)
    }
    geometry.dispose()
  })

  it('uploads exact body and fin poses through a texture with vertex-input headroom', () => {
    const school = new FishSchool(), { mesh, poseTexture, updatePose } = createFishMesh(school)
    const geometryLocations = Object.values(mesh.geometry.attributes).reduce((sum, attribute) => sum + Math.ceil(attribute.itemSize / 4), 0)
    const instanceLocations = 4 + (mesh.instanceColor ? 1 : 0)
    // Reserve room for implicit renderer inputs; counting just our geometry at
    // exactly 16 did not protect the actual browser shader from link failure.
    expect(geometryLocations + instanceLocations).toBeLessThanOrEqual(10)
    const orange = mesh.geometry.getAttribute('foidOrange')
    expect(orange.count).toBe(school.count)
    expect(orange.array.filter(weight => weight > 0).length / school.count).toBeCloseTo(0.28, 1)
    expect(mesh.geometry.hasAttribute('finPose')).toBe(false)
    expect(mesh.geometry.hasAttribute('spineA')).toBe(false)
    expect(poseTexture.image.width).toBe(FISH_POSE_TEXELS)
    expect(poseTexture.image.height).toBe(school.count)
    school.step(1 / 60)
    updatePose()
    const data = poseTexture.image.data
    for (const i of [0, 143, school.count - 1]) {
      let at = i * FISH_POSE_TEXELS * 4
      for (const packed of school.spines.packed) {
        for (let k = 0; k < 4; k++) expect(data[at++]).toBe(packed[i * 4 + k])
      }
      for (let k = 0; k < 4; k++) expect(data[at++]).toBe(school.spines.fins[i * 4 + k])
    }
    const shader = { vertexShader: '#include <beginnormal_vertex>\n#include <begin_vertex>', fragmentShader: '', uniforms: {} }
    mesh.material.onBeforeCompile(shader as never, {} as never)
    expect((shader.uniforms as Record<string, { value: unknown }>).uFoidPose.value).toBe(poseTexture)
    expect(mesh.count).toBe(school.count)
    poseTexture.dispose(); mesh.geometry.dispose(); mesh.material.dispose(); mesh.dispose()
  })

  it('preserves individual floating assemblies while batching their fixed fittings', () => {
    const { group, docks } = createDocks({ map: null, normalMap: null, roughnessMap: null })
    expect(docks).toHaveLength(55)
    const geometries = new Set<BufferGeometry>(), materials = new Set<Material>()
    for (const dock of docks) {
      expect(dock.group.parent).toBe(group)
      // Boards and their UV ranges remain instanced; fixed details share merged meshes.
      expect(dock.group.children.some(child => child instanceof InstancedMesh)).toBe(true)
      expect(dock.group.children.length).toBeLessThan(13)
    }
    group.traverse(object => {
      if (!(object instanceof Mesh)) return
      geometries.add(object.geometry)
      ;(Array.isArray(object.material) ? object.material : [object.material]).forEach(material => materials.add(material))
      for (const value of object.geometry.getAttribute('position').array) {
        if (!Number.isFinite(value)) throw new Error('A dock contains nonfinite geometry')
      }
    })
    geometries.forEach(geometry => geometry.dispose())
    materials.forEach(material => material.dispose())
  })
})
