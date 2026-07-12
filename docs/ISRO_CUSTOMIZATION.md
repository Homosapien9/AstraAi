# Astra AI - ISRO Customization Guide

## Chandrayaan-3 Mission Configuration

Astra AI is pre-configured with Chandrayaan-3 compatible telemetry parameters.

### Key Parameters for Lunar Missions
- LUNAR_ORBIT phase management
- Descent and landing telemetry monitoring
- Communication delay handling (Earth-Moon ~1.3 sec)
- Thermal management in lunar environment

## Mangalyaan (Mars Orbiter Mission)

### Mars-specific Considerations
- Communication delay: 4-24 minutes (one-way)
- Solar conjunction periods (no communication)
- Thermal extremes (-130°C to +80°C)
- Orbital insertion burn monitoring

## Aditya-L1 (Solar Mission)

### L1 Point Operations
- Continuous sun visibility
- Solar radiation monitoring
- Payload instrument thermal management
- Halo orbit station-keeping

## Customizing for a New Mission

1. Add new telemetry parameters in `schemas/spacecraft_ontology.py`
2. Define failure modes in `FAILURE_MODES` dictionary
3. Add mission phase to `MISSION_PHASES` list
4. Update system prompt in `services/llm_service.py`
5. Deploy with `docker-compose -f docker-compose.prod.yml up -d`
