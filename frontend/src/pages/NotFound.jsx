export default function NotFound() {
  return (
    <main className="flex min-h-screen items-center justify-center bg-black px-4 text-slate-100">
      <div className="text-center">
        <h1 className="text-3xl font-bold">404</h1>
        <p className="mt-2 text-slate-400">Page not found</p>
        <a
          href="/"
          className="mt-6 inline-block rounded-xl bg-blue-600 px-5 py-3 font-semibold text-white"
        >
          Return home
        </a>
      </div>
    </main>
  );
}
