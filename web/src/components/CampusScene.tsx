// Karşılama ekranının kampüs çizimi. Renkleri ayar dosyasından gelir; başka üniversitede kendiliğinden uyar.
const WINDOWS = ["10110101", "110__011"]; // 1: ışığı yanan pencere, 0: sönük, _: kapının yeri

function Tree({ x, y, scale }: { x: number; y: number; scale: number }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${scale})`}>
      <path d="M0 0c-14 0-18-14-12-24 2-12 22-12 24 0 6 10 2 24-12 24z" fill="var(--scene-tree)" />
      <path d="M0-8v22" stroke="var(--scene-wall)" strokeWidth="3" strokeLinecap="round" />
    </g>
  );
}

function Building() {
  return (
    <>
      <path d="M218 104l75-20 75 20v6H218z" fill="var(--scene-roof)" />
      <rect x="224" y="110" width="138" height="62" fill="var(--scene-wall)" />
      {WINDOWS.flatMap((row, floor) =>
        [...row].map((state, index) =>
          state === "_" ? null : (
            <rect
              key={`${floor}-${index}`}
              x={229 + index * 17}
              y={118 + floor * 20}
              width="9"
              height="12"
              fill={state === "1" ? "var(--scene-window)" : "var(--scene-far)"}
            />
          ),
        ),
      )}
      <rect x="284" y="142" width="17" height="30" fill="var(--scene-window)" />
    </>
  );
}

export function CampusScene({ wide }: { wide: boolean }) {
  if (!wide) {
    return (
      <svg viewBox="0 0 440 156" preserveAspectRatio="xMidYMax slice" aria-hidden="true" className="block h-33 w-full">
        <g transform="translate(0 -44)">
          <path d="M0 120C60 70 110 60 160 96S270 60 330 74s80 34 110 22V200H0z" fill="var(--scene-far)" />
          <path d="M0 150C70 108 130 118 190 140s150-30 250-6V200H0z" fill="var(--scene-mid)" />
          <Building />
          <path d="M0 176c60-22 120-24 190-8s170 12 250-6v38H0z" fill="var(--scene-ground)" />
          <Tree x={60} y={172} scale={1} />
          <Tree x={96} y={176} scale={0.75} />
          <Tree x={392} y={172} scale={0.95} />
        </g>
      </svg>
    );
  }
  return (
    <svg viewBox="0 0 1152 400" preserveAspectRatio="xMidYMax slice" aria-hidden="true" className="block h-100 w-full">
      <path d="M0 300C140 250 300 240 460 270S700 90 860 100s200 90 292 60V400H0z" fill="var(--scene-far)" />
      <path d="M0 330C180 270 340 290 520 320S860 230 1152 250V400H0z" fill="var(--scene-mid)" />
      <g transform="translate(260 -20) scale(1.95)">
        <Building />
      </g>
      <path d="M0 360c150-46 330-40 520-22s420 0 632-34V400H0z" fill="var(--scene-ground)" />
      <Tree x={120} y={338} scale={1.7} />
      <Tree x={190} y={344} scale={1.2} />
      <Tree x={640} y={336} scale={1.3} />
      <Tree x={1070} y={318} scale={1.8} />
    </svg>
  );
}
